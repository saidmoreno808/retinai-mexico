"""
Patrón Offline-First para RetinAI en zonas rurales con conectividad inestable.

Flujo:
  1. Inferencia local con MedGemma 4B INT4 → resultado inmediato para el médico
  2. Resultado almacenado en SQLite local con estado "pendiente_sincronizacion"
  3. Cuando hay internet → sincronización al servidor central
  4. Servidor ejecuta auditoría pesada con MedGemma 27B
  5. Feedback (score de auditoría, correcciones) regresa al dispositivo edge
"""
from __future__ import annotations

import json
import logging
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, asdict
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, Generator, List, Optional

logger = logging.getLogger(__name__)


class SyncStatus(str, Enum):
    PENDING = "pending"
    SYNCED = "synced"
    FAILED = "failed"
    AUDIT_COMPLETE = "audit_complete"


@dataclass
class LocalCase:
    """Caso clínico almacenado localmente antes de sincronización."""

    case_id: str
    patient_id: str
    clinic_id: str
    created_at: str
    local_result: Dict[str, Any]     # Resultado MedGemma 4B local
    sync_status: SyncStatus = SyncStatus.PENDING
    synced_at: Optional[str] = None
    audit_score: Optional[float] = None
    audit_feedback: Optional[str] = None
    retry_count: int = 0

    def to_row(self) -> Dict[str, Any]:
        return {
            "case_id": self.case_id,
            "patient_id": self.patient_id,
            "clinic_id": self.clinic_id,
            "created_at": self.created_at,
            "local_result": json.dumps(self.local_result, ensure_ascii=False),
            "sync_status": self.sync_status.value,
            "synced_at": self.synced_at,
            "audit_score": self.audit_score,
            "audit_feedback": self.audit_feedback,
            "retry_count": self.retry_count,
        }

    @classmethod
    def from_row(cls, row: Dict[str, Any]) -> "LocalCase":
        return cls(
            case_id=row["case_id"],
            patient_id=row["patient_id"],
            clinic_id=row["clinic_id"],
            created_at=row["created_at"],
            local_result=json.loads(row["local_result"]),
            sync_status=SyncStatus(row["sync_status"]),
            synced_at=row.get("synced_at"),
            audit_score=row.get("audit_score"),
            audit_feedback=row.get("audit_feedback"),
            retry_count=row.get("retry_count", 0),
        )


class LocalCaseStore:
    """
    SQLite local para almacenamiento offline de casos clínicos.

    Todas las escrituras son thread-safe (check_same_thread=False + mutex).
    """

    SCHEMA = """
    CREATE TABLE IF NOT EXISTS cases (
        case_id         TEXT PRIMARY KEY,
        patient_id      TEXT NOT NULL,
        clinic_id       TEXT NOT NULL,
        created_at      TEXT NOT NULL,
        local_result    TEXT NOT NULL,
        sync_status     TEXT NOT NULL DEFAULT 'pending',
        synced_at       TEXT,
        audit_score     REAL,
        audit_feedback  TEXT,
        retry_count     INTEGER NOT NULL DEFAULT 0
    );
    CREATE INDEX IF NOT EXISTS idx_sync_status ON cases (sync_status);
    CREATE INDEX IF NOT EXISTS idx_clinic ON cases (clinic_id, created_at);
    """

    def __init__(self, db_path: str = "retinai_local.db") -> None:
        self.db_path = db_path
        self._lock = threading.Lock()
        self._init_db()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(self.SCHEMA)

    @contextmanager
    def _connect(self) -> Generator[sqlite3.Connection, None, None]:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def save_case(self, case: LocalCase) -> None:
        """Persiste o actualiza un caso local."""
        with self._lock, self._connect() as conn:
            row = case.to_row()
            conn.execute(
                """
                INSERT INTO cases
                    (case_id, patient_id, clinic_id, created_at,
                     local_result, sync_status, synced_at,
                     audit_score, audit_feedback, retry_count)
                VALUES
                    (:case_id, :patient_id, :clinic_id, :created_at,
                     :local_result, :sync_status, :synced_at,
                     :audit_score, :audit_feedback, :retry_count)
                ON CONFLICT(case_id) DO UPDATE SET
                    sync_status    = excluded.sync_status,
                    synced_at      = excluded.synced_at,
                    audit_score    = excluded.audit_score,
                    audit_feedback = excluded.audit_feedback,
                    retry_count    = excluded.retry_count
                """,
                row,
            )

    def get_pending(self, limit: int = 20) -> List[LocalCase]:
        """Retorna casos pendientes de sincronización, ordenados por antigüedad."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM cases WHERE sync_status = 'pending' "
                "ORDER BY created_at ASC LIMIT ?",
                (limit,),
            ).fetchall()
        return [LocalCase.from_row(dict(r)) for r in rows]

    def get_failed(self, max_retries: int = 3) -> List[LocalCase]:
        """Retorna casos fallidos con menos de max_retries intentos."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM cases WHERE sync_status = 'failed' AND retry_count < ?",
                (max_retries,),
            ).fetchall()
        return [LocalCase.from_row(dict(r)) for r in rows]

    def mark_synced(self, case_id: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE cases SET sync_status = 'synced', synced_at = ? WHERE case_id = ?",
                (datetime.utcnow().isoformat(), case_id),
            )

    def mark_failed(self, case_id: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE cases SET sync_status = 'failed', retry_count = retry_count + 1 "
                "WHERE case_id = ?",
                (case_id,),
            )

    def update_audit(self, case_id: str, score: float, feedback: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE cases SET sync_status = 'audit_complete', "
                "audit_score = ?, audit_feedback = ? WHERE case_id = ?",
                (score, feedback, case_id),
            )

    def stats(self) -> Dict[str, int]:
        """Retorna conteo por estado para dashboard."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT sync_status, COUNT(*) as n FROM cases GROUP BY sync_status"
            ).fetchall()
        return {r["sync_status"]: r["n"] for r in rows}

    def get_case(self, case_id: str) -> Optional[LocalCase]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM cases WHERE case_id = ?", (case_id,)
            ).fetchone()
        return LocalCase.from_row(dict(row)) if row else None


def _is_online(host: str = "8.8.8.8", port: int = 53, timeout: float = 2.0) -> bool:
    """Verifica conectividad de red intentando abrir un socket TCP."""
    import socket
    try:
        socket.setdefaulttimeout(timeout)
        socket.socket(socket.AF_INET, socket.SOCK_STREAM).connect((host, port))
        return True
    except OSError:
        return False


class SyncWorker:
    """
    Worker de sincronización en background.

    Cuando detecta conectividad, envía los casos pendientes al servidor central.
    El servidor responde con el resultado de la auditoría MedGemma 27B.
    """

    def __init__(
        self,
        store: LocalCaseStore,
        sync_fn: Callable[[LocalCase], Dict[str, Any]],
        check_interval_s: float = 30.0,
        max_retries: int = 3,
    ) -> None:
        """
        Args:
            store: Base de datos local SQLite.
            sync_fn: Función que recibe un LocalCase y lo envía al servidor.
                     Debe retornar {'audit_score': float, 'audit_feedback': str}
                     o lanzar una excepción si falla.
            check_interval_s: Segundos entre chequeos de conectividad.
            max_retries: Intentos máximos antes de abandonar un caso.
        """
        self.store = store
        self.sync_fn = sync_fn
        self.check_interval_s = check_interval_s
        self.max_retries = max_retries
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        """Inicia el worker en un thread daemon."""
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, daemon=True, name="SyncWorker")
        self._thread.start()
        logger.info("SyncWorker iniciado")

    def stop(self) -> None:
        """Detiene el worker limpiamente."""
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=5.0)
        logger.info("SyncWorker detenido")

    def _run(self) -> None:
        while not self._stop_event.is_set():
            try:
                if _is_online():
                    self._sync_pending()
                    self._retry_failed()
            except Exception as e:
                logger.error(f"Error en ciclo de sincronizacion: {e}")
            self._stop_event.wait(timeout=self.check_interval_s)

    def _sync_pending(self) -> None:
        pending = self.store.get_pending(limit=20)
        for case in pending:
            self._sync_case(case)

    def _retry_failed(self) -> None:
        failed = self.store.get_failed(max_retries=self.max_retries)
        for case in failed:
            self._sync_case(case)

    def _sync_case(self, case: LocalCase) -> None:
        try:
            logger.info(f"Sincronizando caso {case.case_id}...")
            result = self.sync_fn(case)
            audit_score = float(result.get("audit_score", 0.0))
            audit_feedback = str(result.get("audit_feedback", ""))
            self.store.update_audit(case.case_id, audit_score, audit_feedback)
            logger.info(f"Caso {case.case_id} sincronizado. Score: {audit_score:.2f}")
        except Exception as e:
            logger.warning(f"Fallo sync caso {case.case_id}: {e}")
            self.store.mark_failed(case.case_id)


class OfflineFirstPipeline:
    """
    Pipeline principal offline-first para RetinAI.

    Uso típico en clínica rural:
        pipeline = OfflineFirstPipeline(db_path="retinai_local.db")
        pipeline.start_sync()  # inicia worker en background

        # Procesar caso (siempre funciona, con o sin internet)
        result = pipeline.process_case(patient_id, clinic_id, clinical_state)
        print(result["local_dr_grade"])   # disponible inmediatamente
        print(result["sync_status"])       # "pending" hasta que haya internet
    """

    def __init__(
        self,
        db_path: str = "retinai_local.db",
        local_inference_fn: Optional[Callable[[Dict], Dict]] = None,
        server_sync_fn: Optional[Callable[[LocalCase], Dict]] = None,
        check_interval_s: float = 30.0,
    ) -> None:
        """
        Args:
            db_path: Ruta a la base de datos SQLite local.
            local_inference_fn: Función de inferencia local con MedGemma 4B INT4.
                                 Recibe ClinicalState dict, retorna dict con resultados.
            server_sync_fn: Función de sincronización al servidor central.
                            Recibe LocalCase, retorna {'audit_score', 'audit_feedback'}.
            check_interval_s: Intervalo de chequeo de conectividad en segundos.
        """
        self.store = LocalCaseStore(db_path=db_path)
        self._local_fn = local_inference_fn or self._default_local_fn
        self._sync_fn = server_sync_fn or self._default_sync_fn
        self._worker = SyncWorker(
            store=self.store,
            sync_fn=self._sync_fn,
            check_interval_s=check_interval_s,
        )

    def start_sync(self) -> None:
        """Inicia sincronización en background."""
        self._worker.start()

    def stop_sync(self) -> None:
        """Detiene sincronización en background."""
        self._worker.stop()

    def process_case(
        self,
        patient_id: str,
        clinic_id: str,
        clinical_state: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Procesa un caso clínico de forma offline-first.

        1. Ejecuta inferencia local inmediatamente.
        2. Persiste resultado en SQLite.
        3. La sincronización ocurre en background cuando hay internet.

        Args:
            patient_id: Identificador del paciente.
            clinic_id: Identificador de la clínica.
            clinical_state: Dict con estado clínico (ClinicalState).

        Returns:
            Dict con resultado local inmediato + case_id para seguimiento.
        """
        case_id = str(uuid.uuid4())
        now = datetime.utcnow().isoformat()

        # Inferencia local (siempre disponible)
        try:
            local_result = self._local_fn(clinical_state)
        except Exception as e:
            logger.error(f"Error en inferencia local: {e}")
            local_result = {
                "error": str(e),
                "dr_grade": None,
                "triage_level": "amarillo",
                "requires_human_review": True,
            }

        # Persistir en SQLite
        case = LocalCase(
            case_id=case_id,
            patient_id=patient_id,
            clinic_id=clinic_id,
            created_at=now,
            local_result=local_result,
        )
        self.store.save_case(case)

        return {
            "case_id": case_id,
            "sync_status": SyncStatus.PENDING.value,
            "local_result": local_result,
            "message": "Resultado local listo. Auditoría completa disponible cuando haya conectividad.",
        }

    def get_case_status(self, case_id: str) -> Optional[Dict[str, Any]]:
        """Retorna el estado actual de un caso (incluye audit si ya sincronizó)."""
        case = self.store.get_case(case_id)
        if case is None:
            return None
        d = asdict(case)
        d["sync_status"] = case.sync_status.value
        return d

    def dashboard_stats(self) -> Dict[str, Any]:
        """Estadísticas para el dashboard de la clínica."""
        stats = self.store.stats()
        total = sum(stats.values())
        return {
            "total_cases": total,
            "pending_sync": stats.get("pending", 0),
            "synced": stats.get("synced", 0),
            "audit_complete": stats.get("audit_complete", 0),
            "failed": stats.get("failed", 0),
            "sync_rate_pct": (
                round((stats.get("synced", 0) + stats.get("audit_complete", 0)) / total * 100, 1)
                if total > 0 else 0.0
            ),
        }

    # Implementaciones por defecto (stub) ----------------------------------------

    @staticmethod
    def _default_local_fn(clinical_state: Dict) -> Dict:
        """
        Stub: reemplazar con llamada real a MedGemma 4B INT4.
        En producción: carga modelo cuantizado y ejecuta inferencia local.
        """
        logger.warning("Usando stub local_inference_fn — resultado simulado")
        return {
            "dr_grade": 2,
            "dr_grade_label": "Retinopatía Diabética Moderada",
            "confidence": 0.75,
            "triage_level": "amarillo",
            "requires_referral": True,
            "model": "MedGemma-4B-INT4-stub",
        }

    @staticmethod
    def _default_sync_fn(case: LocalCase) -> Dict:
        """
        Stub: reemplazar con llamada real al servidor central.
        En producción: POST a API del servidor → MedGemma 27B audita la nota.
        """
        logger.warning(f"Usando stub sync_fn para caso {case.case_id}")
        return {
            "audit_score": 0.85,
            "audit_feedback": "Nota cumple NOM-004. Sugerencia: agregar peso/talla.",
        }


# ---------------------------------------------------------------------------
# Demo CLI
# ---------------------------------------------------------------------------

def _demo() -> None:
    """Demo funcional del patrón offline-first con datos sintéticos."""
    import tempfile

    print("=== Demo OfflineFirstPipeline ===\n")

    # Usar DB temporal para el demo
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        db_path = f.name

    pipeline = OfflineFirstPipeline(db_path=db_path)
    pipeline.start_sync()

    # Simular 3 casos clínicos
    for i in range(3):
        state = {
            "patient_id": f"P-{i+1:04d}",
            "clinic_id": "IMSS-JAL-001",
            "fundus_image_path": f"/tmp/fundus_{i}.jpg",
            "vital_signs": {"ta_sistolica": 130 + i * 5, "ta_diastolica": 85},
        }
        result = pipeline.process_case(
            patient_id=state["patient_id"],
            clinic_id=state["clinic_id"],
            clinical_state=state,
        )
        print(f"Caso {result['case_id'][:8]}... procesado.")
        print(f"  DR Grade local   : {result['local_result'].get('dr_grade')}")
        print(f"  Triage local     : {result['local_result'].get('triage_level')}")
        print(f"  Sync status      : {result['sync_status']}\n")

    # Esperar un poco para que el worker intente sincronizar
    print("Esperando sincronizacion (3s)...")
    time.sleep(3)

    stats = pipeline.dashboard_stats()
    print("Dashboard stats:")
    for k, v in stats.items():
        print(f"  {k}: {v}")

    pipeline.stop_sync()

    # Limpiar
    Path(db_path).unlink(missing_ok=True)
    print("\nDemo completo.")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    _demo()
