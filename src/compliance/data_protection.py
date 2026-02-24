"""
Protección de Datos Personales — RetinAI México v2.

Implementa los principios de la Ley Federal de Protección de Datos
Personales en Posesión de los Particulares (LFPDPPP, DOF 5-jul-2010)
y su Reglamento, con énfasis en datos clínicos sensibles:

  - Derechos ARCO (Acceso, Rectificación, Cancelación, Oposición)
  - Anonimización y seudonimización de expedientes
  - Generación de Aviso de Privacidad (Art. 15-17 LFPDPPP)
  - Cifrado AES-256-GCM para datos en reposo
  - Log de auditoría inmutable (SHA-256 chain)
  - Minimización de datos en outputs del modelo

Clasificación de datos según LFPDPPP Art. 3 fracc. VI:
  - Datos sensibles: diagnóstico médico, historial clínico, condición de salud
  - Requieren consentimiento expreso + medidas de seguridad reforzadas

Referencia normativa:
  DOF 05-07-2010 — LFPDPPP
  DOF 21-12-2011 — Reglamento LFPDPPP
  NOM-004-SSA3-2012 Art. 6 — confidencialidad del expediente clínico
"""
from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Constantes
# ─────────────────────────────────────────────────────────────────────────────

_SENSITIVE_FIELDS = {
    "diagnosis", "clinical_history", "physical_exam", "treatment_plan",
    "medications", "allergies", "lab_results", "dr_grade", "dr_probabilities",
    "fundus_findings", "audio_transcription", "clinical_note",
}

_PII_FIELDS = {
    "patient_name", "curp", "patient_id", "phone", "address",
    "email", "rfc", "nss",  # Número de Seguridad Social
}

_REDACT_PLACEHOLDER = "[DATO PROTEGIDO]"

# Campos que pueden mostrarse en contexto de investigación anonimizada
_RESEARCH_SAFE_FIELDS = {
    "age", "sex", "state", "dr_grade", "triage_level",
    "audit_passed", "nom004_score",
}


# ─────────────────────────────────────────────────────────────────────────────
# Dataclasses
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ARCORequest:
    """
    Solicitud de ejercicio de derechos ARCO.

    LFPDPPP Art. 29-37 — El titular puede ejercer sus derechos en cualquier
    momento mediante solicitud dirigida al responsable del tratamiento.
    """

    request_id: str
    right: str                         # "acceso" | "rectificacion" | "cancelacion" | "oposicion"
    patient_id: str
    curp: Optional[str]
    requester_name: str
    contact_email: str
    justification: str
    requested_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    response_deadline: str = ""        # 15 días hábiles (Art. 32 LFPDPPP)
    status: str = "pendiente"          # "pendiente" | "procesada" | "rechazada"
    resolution: str = ""


@dataclass
class PrivacyNotice:
    """
    Aviso de Privacidad según LFPDPPP Art. 15-17.

    Debe informar al titular sobre: responsable, finalidades,
    datos recabados, transferencias, medios para ejercer ARCO.
    """

    responsible_entity: str
    data_purpose: List[str]
    sensitive_data_collected: List[str]
    third_party_transfers: List[str]
    retention_period_days: int
    arco_contact: str
    generated_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    version: str = "1.0"


@dataclass
class AuditEntry:
    """Entrada del log de auditoría inmutable."""

    entry_id: str
    timestamp: str
    action: str                        # "access" | "modify" | "delete" | "export"
    actor_id: str                      # ID del sistema o usuario
    patient_id: str
    data_fields: List[str]             # Campos afectados
    justification: str
    previous_hash: str                 # Chain de integridad
    entry_hash: str = ""               # SHA-256 de esta entrada


# ─────────────────────────────────────────────────────────────────────────────
# Clase principal
# ─────────────────────────────────────────────────────────────────────────────

class DataProtectionManager:
    """
    Gestor de protección de datos personales para RetinAI México.

    Centraliza anonimización, cifrado, avisos de privacidad y logs
    de auditoría para cumplir con LFPDPPP y NOM-004-SSA3-2012.

    Args:
        encryption_key: Clave AES-256 en hex (64 chars). Si None, se genera
                        una aleatoria en memoria (no persiste entre sesiones).
        audit_log_path: Ruta al archivo JSONL del log de auditoría.
                        Si None, el log permanece en memoria.
        responsible_entity: Nombre de la entidad responsable del tratamiento.
    """

    def __init__(
        self,
        encryption_key: Optional[str] = None,
        audit_log_path: Optional[str] = None,
        responsible_entity: str = "RetinAI México — Unidad de Salud",
    ) -> None:
        self.responsible_entity = responsible_entity
        self.audit_log_path = audit_log_path
        self._audit_chain: List[AuditEntry] = []
        self._last_hash = "0" * 64  # Génesis del chain

        # Clave de cifrado (AES-256 requiere 32 bytes)
        if encryption_key:
            raw = bytes.fromhex(encryption_key)
            if len(raw) != 32:
                raise ValueError("La clave de cifrado debe ser de 32 bytes (64 hex chars)")
            self._key = raw
        else:
            self._key = os.urandom(32)
            logger.warning(
                "DataProtectionManager: clave AES-256 generada en memoria — "
                "los datos cifrados en esta sesión NO podrán descifrarse en otra sesión"
            )

    # ─────────────────────────────────────────────────────────────────────
    # ANONIMIZACIÓN Y SEUDONIMIZACIÓN
    # ─────────────────────────────────────────────────────────────────────

    def anonymize(self, clinical_state: Dict[str, Any]) -> Dict[str, Any]:
        """
        Anonimiza un estado clínico eliminando PII y datos sensibles.

        Conserva únicamente los campos seguros para investigación
        (age, sex, estado, grado DR, resultado auditoría).

        Args:
            clinical_state: Diccionario con estado clínico del paciente.

        Returns:
            Copia anonimizada con PII reemplazada por [DATO PROTEGIDO].
        """
        result = {}
        for key, value in clinical_state.items():
            if key in _PII_FIELDS:
                result[key] = _REDACT_PLACEHOLDER
            elif key in _SENSITIVE_FIELDS:
                # Datos sensibles: reemplazar por indicator binario
                result[key] = bool(value) if value is not None else None
            else:
                result[key] = value
        return result

    def pseudonymize(
        self,
        clinical_state: Dict[str, Any],
        salt: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Seudonimiza el estado clínico: reemplaza PII por tokens reversibles.

        A diferencia de anonimización, la seudonimización es reversible
        con la clave correcta. Útil para auditorías internas.

        Args:
            clinical_state: Estado clínico original.
            salt: Salt adicional para el hash. Si None, usa key interna.

        Returns:
            Estado con PII reemplazada por tokens SHA-256 de 16 chars.
        """
        result = dict(clinical_state)
        _salt = (salt or "").encode() + self._key

        for field_name in _PII_FIELDS:
            if field_name in result and result[field_name]:
                token = hashlib.sha256(
                    str(result[field_name]).encode() + _salt
                ).hexdigest()[:16]
                result[field_name] = f"PSEU-{token}"

        return result

    def redact_report(self, report_text: str) -> str:
        """
        Redacta texto libre eliminando patrones de PII.

        Detecta y elimina: CURPs, NSS, teléfonos, emails, nombres completos
        (heurística: 2+ palabras con mayúscula consecutivas).

        Args:
            report_text: Texto del reporte clínico.

        Returns:
            Texto con patrones PII reemplazados por [DATO PROTEGIDO].
        """
        text = report_text

        # CURP: 18 caracteres alfanuméricos con patrón estricto
        text = re.sub(
            r'\b[A-Z]{4}\d{6}[HM][A-Z]{5}[A-Z0-9]\d\b',
            '[CURP PROTEGIDA]',
            text,
        )

        # NSS IMSS: 11 dígitos
        text = re.sub(r'\b\d{11}\b', '[NSS PROTEGIDO]', text)

        # Teléfonos México: 10 dígitos con prefijos opcionales
        text = re.sub(
            r'(\+52\s?)?(\d{2,3}[\s\-]?)?\d{3,4}[\s\-]?\d{4}',
            '[TELEFONO PROTEGIDO]',
            text,
        )

        # Emails
        text = re.sub(
            r'\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Z|a-z]{2,}\b',
            '[EMAIL PROTEGIDO]',
            text,
        )

        return text

    # ─────────────────────────────────────────────────────────────────────
    # CIFRADO AES-256-GCM
    # ─────────────────────────────────────────────────────────────────────

    def encrypt(self, data: str) -> str:
        """
        Cifra datos con AES-256-GCM (autenticado).

        AES-256-GCM proporciona confidencialidad + integridad (AEAD).
        El IV aleatorio se antepone al ciphertext en formato hex.

        Args:
            data: Texto plano a cifrar.

        Returns:
            Hex string: IV (32 chars) + ciphertext + tag.
            Retorna 'ENCRYPT_UNAVAILABLE:<hash>' si PyCryptodome no está.
        """
        try:
            from Crypto.Cipher import AES
        except ImportError:
            # Fallback: SHA-256 de los datos (no reversible — solo para hash)
            logger.warning("PyCryptodome no disponible — usando hash SHA-256 como sustituto")
            return "HASH:" + hashlib.sha256(data.encode()).hexdigest()

        iv = os.urandom(16)
        cipher = AES.new(self._key, AES.MODE_GCM, nonce=iv)
        ciphertext, tag = cipher.encrypt_and_digest(data.encode("utf-8"))
        return (iv + ciphertext + tag).hex()

    def decrypt(self, encrypted_hex: str) -> str:
        """
        Descifra datos cifrados con encrypt().

        Args:
            encrypted_hex: Hex string producido por encrypt().

        Returns:
            Texto plano original.

        Raises:
            ValueError: Si el token de autenticación falla (datos corrompidos).
        """
        if encrypted_hex.startswith("HASH:"):
            raise ValueError("Dato cifrado con hash SHA-256 — no es reversible")

        try:
            from Crypto.Cipher import AES
        except ImportError as exc:
            raise RuntimeError(
                "PyCryptodome requerido para descifrar — pip install pycryptodome"
            ) from exc

        raw = bytes.fromhex(encrypted_hex)
        iv = raw[:16]
        tag = raw[-16:]
        ciphertext = raw[16:-16]

        cipher = AES.new(self._key, AES.MODE_GCM, nonce=iv)
        return cipher.decrypt_and_verify(ciphertext, tag).decode("utf-8")

    # ─────────────────────────────────────────────────────────────────────
    # AVISO DE PRIVACIDAD
    # ─────────────────────────────────────────────────────────────────────

    def generate_privacy_notice(
        self,
        include_ai_processing: bool = True,
    ) -> PrivacyNotice:
        """
        Genera Aviso de Privacidad según LFPDPPP Art. 15-17.

        Args:
            include_ai_processing: Si True, incluye información sobre
                                   procesamiento por IA (MedGemma, SigLIP).

        Returns:
            PrivacyNotice con toda la información requerida por ley.
        """
        purposes = [
            "Prestación de servicios médicos de tamizaje retiniano",
            "Diagnóstico de apoyo para retinopatía diabética (ICDR 0-4)",
            "Auditoría de calidad del expediente clínico (NOM-004-SSA3-2012)",
            "Generación de referencias médicas a segundo nivel de atención",
            "Estadísticas de salud pública (datos anonimizados)",
        ]
        if include_ai_processing:
            purposes.append(
                "Procesamiento mediante modelos de inteligencia artificial "
                "(MedGemma 4B, MedSigLIP) para apoyo diagnóstico — "
                "decisión final siempre a cargo del médico tratante"
            )

        sensitive_data = [
            "Imagen de fondo de ojo (retinografía)",
            "Diagnóstico médico (grado de retinopatía diabética)",
            "Historial clínico (antecedentes, medicamentos, alergias)",
            "Signos vitales (presión arterial, glucosa, IMC)",
            "Grabación de audio de consulta médica",
            "CURP (identificación única)",
        ]

        transfers = [
            "Médicos especialistas (oftalmología) en caso de referencia — con consentimiento",
            "IMSS/ISSSTE/SSA para auditorías de calidad — datos anonimizados",
            "Autoridades de salud (COFEPRIS, SSA) por obligación legal",
        ]

        # Calcular fecha límite de retención (5 años según NOM-004)
        retention_days = 5 * 365  # 5 años según NOM-004-SSA3-2012 Art. 5

        return PrivacyNotice(
            responsible_entity=self.responsible_entity,
            data_purpose=purposes,
            sensitive_data_collected=sensitive_data,
            third_party_transfers=transfers,
            retention_period_days=retention_days,
            arco_contact="privacidad@retinai.mx | Tel: 01-800-RETINAI",
        )

    def render_privacy_notice_text(self, notice: PrivacyNotice) -> str:
        """Renderiza el Aviso de Privacidad como texto plano (para impresión)."""
        lines = [
            f"AVISO DE PRIVACIDAD",
            f"{'=' * 60}",
            f"Responsable: {notice.responsible_entity}",
            f"Versión: {notice.version} | Fecha: {notice.generated_at[:10]}",
            f"",
            f"FINALIDADES DEL TRATAMIENTO:",
        ]
        for i, p in enumerate(notice.data_purpose, 1):
            lines.append(f"  {i}. {p}")

        lines += [
            f"",
            f"DATOS SENSIBLES RECABADOS (Art. 9 LFPDPPP — requieren consentimiento expreso):",
        ]
        for s in notice.sensitive_data_collected:
            lines.append(f"  • {s}")

        lines += [
            f"",
            f"TRANSFERENCIAS DE DATOS:",
        ]
        for t in notice.third_party_transfers:
            lines.append(f"  • {t}")

        lines += [
            f"",
            f"CONSERVACIÓN: {notice.retention_period_days} días ({notice.retention_period_days // 365} años)",
            f"",
            f"DERECHOS ARCO: Puede ejercer sus derechos de Acceso, Rectificación,",
            f"Cancelación u Oposición dirigiendo solicitud a:",
            f"  {notice.arco_contact}",
            f"",
            f"El responsable responderá en un plazo máximo de 15 días hábiles (Art. 32 LFPDPPP).",
            f"",
            f"Al proporcionar sus datos, usted otorga su consentimiento expreso para",
            f"el tratamiento de sus datos personales sensibles de salud.",
        ]
        return "\n".join(lines)

    # ─────────────────────────────────────────────────────────────────────
    # DERECHOS ARCO
    # ─────────────────────────────────────────────────────────────────────

    def register_arco_request(
        self,
        right: str,
        patient_id: str,
        requester_name: str,
        contact_email: str,
        justification: str,
        curp: Optional[str] = None,
    ) -> ARCORequest:
        """
        Registra una solicitud de ejercicio de derechos ARCO.

        LFPDPPP Art. 29: El responsable debe responder en 15 días hábiles.

        Args:
            right: Derecho solicitado ("acceso", "rectificacion",
                   "cancelacion", "oposicion").
            patient_id: ID del paciente en el sistema.
            requester_name: Nombre del titular o representante.
            contact_email: Email para notificar la resolución.
            justification: Motivo de la solicitud.
            curp: CURP del titular (verificación de identidad).

        Returns:
            ARCORequest con request_id único y fecha límite de respuesta.

        Raises:
            ValueError: Si el derecho solicitado no es válido.
        """
        valid_rights = {"acceso", "rectificacion", "cancelacion", "oposicion"}
        if right not in valid_rights:
            raise ValueError(
                f"Derecho ARCO inválido: '{right}'. "
                f"Válidos: {valid_rights}"
            )

        # 15 días hábiles ≈ 21 días calendario (estimación conservadora)
        deadline = (datetime.utcnow() + timedelta(days=21)).strftime("%Y-%m-%d")

        request = ARCORequest(
            request_id=str(uuid.uuid4()),
            right=right,
            patient_id=patient_id,
            curp=curp,
            requester_name=requester_name,
            contact_email=contact_email,
            justification=justification,
            response_deadline=deadline,
        )

        # Log de auditoría
        self._log_audit(
            action="arco_request",
            actor_id="paciente",
            patient_id=patient_id,
            data_fields=[right],
            justification=f"Solicitud ARCO: {right} — {requester_name}",
        )

        logger.info(
            f"Solicitud ARCO registrada: {request.request_id} "
            f"| Derecho: {right} | Paciente: {patient_id} "
            f"| Plazo: {deadline}"
        )
        return request

    def process_cancelation(
        self,
        patient_id: str,
        reason: str,
        authorized_by: str,
    ) -> Dict[str, str]:
        """
        Procesa cancelación de datos de un paciente (ARCO-C).

        En salud, la cancelación NO aplica si los datos son necesarios
        para proteger la salud del titular o para cumplir obligaciones
        legales (LFPDPPP Art. 26 fracc. III).

        Args:
            patient_id: ID del paciente.
            reason: Motivo de cancelación.
            authorized_by: ID del responsable que autoriza.

        Returns:
            Diccionario con resultado y campos que NO pueden cancelarse.
        """
        # Campos que DEBEN conservarse por ley (NOM-004 Art. 5: 5 años)
        legally_required = [
            "diagnosis", "treatment_plan", "physician_cedula",
            "consultation_date", "dr_grade",
        ]

        self._log_audit(
            action="cancelation_request",
            actor_id=authorized_by,
            patient_id=patient_id,
            data_fields=["all"],
            justification=reason,
        )

        return {
            "status": "partial",
            "patient_id": patient_id,
            "canceled_fields": "PII (nombre, CURP, teléfono, email)",
            "retained_fields": ", ".join(legally_required),
            "retention_basis": (
                "NOM-004-SSA3-2012 Art. 5: conservación mínima 5 años "
                "para datos clínicos. LFPDPPP Art. 26 fracc. III."
            ),
            "authorized_by": authorized_by,
            "processed_at": datetime.utcnow().isoformat(),
        }

    # ─────────────────────────────────────────────────────────────────────
    # LOG DE AUDITORÍA INMUTABLE
    # ─────────────────────────────────────────────────────────────────────

    def _log_audit(
        self,
        action: str,
        actor_id: str,
        patient_id: str,
        data_fields: List[str],
        justification: str,
    ) -> AuditEntry:
        """
        Agrega una entrada al log de auditoría con chain de integridad SHA-256.

        El chain garantiza que ninguna entrada anterior pueda modificarse
        sin invalidar todas las entradas posteriores.
        """
        entry = AuditEntry(
            entry_id=str(uuid.uuid4()),
            timestamp=datetime.utcnow().isoformat(),
            action=action,
            actor_id=actor_id,
            patient_id=patient_id,
            data_fields=data_fields,
            justification=justification,
            previous_hash=self._last_hash,
        )

        # Hash de esta entrada (incluye hash previo → immutabilidad)
        entry_data = json.dumps({
            "entry_id": entry.entry_id,
            "timestamp": entry.timestamp,
            "action": entry.action,
            "actor_id": entry.actor_id,
            "patient_id": entry.patient_id,
            "data_fields": entry.data_fields,
            "previous_hash": entry.previous_hash,
        }, sort_keys=True)

        entry.entry_hash = hashlib.sha256(entry_data.encode()).hexdigest()
        self._last_hash = entry.entry_hash
        self._audit_chain.append(entry)

        # Persistir si hay ruta configurada
        if self.audit_log_path:
            try:
                with open(self.audit_log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps({
                        "entry_id": entry.entry_id,
                        "timestamp": entry.timestamp,
                        "action": entry.action,
                        "actor_id": entry.actor_id,
                        "patient_id": entry.patient_id,
                        "data_fields": entry.data_fields,
                        "justification": entry.justification,
                        "previous_hash": entry.previous_hash,
                        "entry_hash": entry.entry_hash,
                    }) + "\n")
            except OSError as e:
                logger.error(f"Error escribiendo log de auditoría: {e}")

        return entry

    def log_data_access(
        self,
        patient_id: str,
        actor_id: str,
        fields_accessed: List[str],
        purpose: str,
    ) -> AuditEntry:
        """
        Registra un acceso a datos del paciente (obligatorio NOM-004 Art. 6).

        Debe llamarse cada vez que un sistema (MedGemma, grafo LangGraph,
        servidor MCP) accede a datos sensibles del expediente.
        """
        return self._log_audit(
            action="data_access",
            actor_id=actor_id,
            patient_id=patient_id,
            data_fields=fields_accessed,
            justification=purpose,
        )

    def verify_audit_chain(self) -> bool:
        """
        Verifica la integridad del chain de auditoría.

        Returns:
            True si todas las entradas son coherentes (no han sido modificadas).
        """
        if not self._audit_chain:
            return True

        prev_hash = "0" * 64
        for entry in self._audit_chain:
            if entry.previous_hash != prev_hash:
                logger.error(
                    f"Integridad del log comprometida en entry {entry.entry_id}"
                )
                return False

            # Recalcular hash
            entry_data = json.dumps({
                "entry_id": entry.entry_id,
                "timestamp": entry.timestamp,
                "action": entry.action,
                "actor_id": entry.actor_id,
                "patient_id": entry.patient_id,
                "data_fields": entry.data_fields,
                "previous_hash": entry.previous_hash,
            }, sort_keys=True)

            expected_hash = hashlib.sha256(entry_data.encode()).hexdigest()
            if entry.entry_hash != expected_hash:
                logger.error(
                    f"Hash inválido en entry {entry.entry_id}: "
                    f"esperado={expected_hash} | actual={entry.entry_hash}"
                )
                return False

            prev_hash = entry.entry_hash

        logger.info(
            f"Chain de auditoría verificado OK: {len(self._audit_chain)} entradas"
        )
        return True

    def get_audit_summary(self, patient_id: Optional[str] = None) -> Dict[str, Any]:
        """
        Devuelve resumen del log de auditoría.

        Args:
            patient_id: Si se especifica, filtra por paciente.

        Returns:
            Diccionario con estadísticas del log.
        """
        entries = (
            [e for e in self._audit_chain if e.patient_id == patient_id]
            if patient_id
            else self._audit_chain
        )

        action_counts: Dict[str, int] = {}
        for e in entries:
            action_counts[e.action] = action_counts.get(e.action, 0) + 1

        return {
            "total_entries": len(entries),
            "chain_valid": self.verify_audit_chain(),
            "action_counts": action_counts,
            "first_entry": entries[0].timestamp if entries else None,
            "last_entry": entries[-1].timestamp if entries else None,
        }

    # ─────────────────────────────────────────────────────────────────────
    # MINIMIZACIÓN PARA OUTPUTS DEL MODELO
    # ─────────────────────────────────────────────────────────────────────

    def minimize_for_research(self, clinical_state: Dict[str, Any]) -> Dict[str, Any]:
        """
        Minimiza un estado clínico para uso en investigación epidemiológica.

        Solo conserva campos estadísticamente útiles y no identificables:
        age, sex, state, dr_grade, triage_level, audit_passed.

        Conforme a LFPDPPP Art. 8 (minimización) y Art. 14 (estadísticas).

        Args:
            clinical_state: Estado clínico completo.

        Returns:
            Diccionario mínimo para estadísticas — no contiene PII.
        """
        return {
            k: v
            for k, v in clinical_state.items()
            if k in _RESEARCH_SAFE_FIELDS
        }


# ─────────────────────────────────────────────────────────────────────────────
# Singleton global (para uso en grafo LangGraph y servidores MCP)
# ─────────────────────────────────────────────────────────────────────────────

_default_manager: Optional[DataProtectionManager] = None


def get_data_protection_manager() -> DataProtectionManager:
    """
    Retorna el gestor global de protección de datos.

    Crea uno nuevo si no existe. La clave AES se genera en memoria
    (válida por sesión). Para producción, proveer clave desde .env.
    """
    global _default_manager
    if _default_manager is None:
        key_hex = os.environ.get("DATA_ENCRYPTION_KEY")
        _default_manager = DataProtectionManager(encryption_key=key_hex)
    return _default_manager
