"""Sube el checkpoint de entrenamiento desde Kaggle a HuggingFace Hub.

Uso en celda Kaggle:
    %run /kaggle/working/hf_upload.py

Uso como script:
    python hf_upload.py
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import HfApi, create_repo, upload_file, upload_folder


# ── Configuración ─────────────────────────────────────────────────────────────

@dataclass
class Config:
    """Parámetros de subida. Edita antes de ejecutar."""

    repo_name:       str  = "retinai-medgemma-r1-checkpoint"
    checkpoint_dir:  str  = "/kaggle/working/checkpoints"
    metadata_path:   str  = "/kaggle/working/training_metadata.json"
    ronda:           int  = 1
    privado:         bool = True


# ── Helpers ───────────────────────────────────────────────────────────────────

def get_hf_token() -> str:
    """Obtiene HF_TOKEN desde Kaggle Secrets o variable de entorno."""
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret("HF_TOKEN")
    except Exception:
        token = __import__("os").getenv("HF_TOKEN", "")
        if not token:
            raise EnvironmentError(
                "HF_TOKEN no encontrado. "
                "Agregalo en Kaggle → Settings → Secrets."
            )
        return token


def find_latest_checkpoint(checkpoint_dir: str) -> Path:
    """Retorna el directorio del checkpoint con mayor número de step."""
    base = Path(checkpoint_dir)
    checkpoints = sorted(
        [d for d in base.glob("checkpoint-*") if d.is_dir()],
        key=lambda p: int(p.name.split("-")[1]),
    )
    if not checkpoints:
        raise FileNotFoundError(f"Sin checkpoints en {checkpoint_dir!r}")
    return checkpoints[-1]


def load_metadata(metadata_path: str) -> dict:
    """Carga metadatos de entrenamiento si existen."""
    path = Path(metadata_path)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def size_mb(directory: Path) -> float:
    """Calcula tamaño en MB de un directorio recursivamente."""
    return sum(f.stat().st_size for f in directory.rglob("*") if f.is_file()) / 1e6


# ── Main ──────────────────────────────────────────────────────────────────────

def main(cfg: Config) -> None:
    """Ejecuta el flujo completo de subida a HuggingFace."""

    # Token y API
    hf_token = get_hf_token()
    api      = HfApi(token=hf_token)
    username = api.whoami()["name"]
    repo_id  = f"{username}/{cfg.repo_name}"
    print(f"Usuario : {username}")
    print(f"Repo    : https://huggingface.co/{repo_id}")

    # Crear repo (idempotente)
    create_repo(
        repo_id,
        token=hf_token,
        repo_type="model",
        exist_ok=True,
        private=cfg.privado,
    )
    print("Repo    : OK")

    # Checkpoint a subir
    ckpt_dir = find_latest_checkpoint(cfg.checkpoint_dir)
    mb       = size_mb(ckpt_dir)
    print(f"Checkpoint : {ckpt_dir.name}  ({mb:.1f} MB)")

    # Metadatos
    meta   = load_metadata(cfg.metadata_path)
    step   = meta.get("global_step", "?")
    epochs = meta.get("estimated_epoch_completed", "?")
    qwk    = meta.get("val_qwk_round1", "N/A")

    # Subir pesos
    print(f"\nSubiendo {mb:.0f} MB a HuggingFace...")
    upload_folder(
        folder_path=str(ckpt_dir),
        repo_id=repo_id,
        token=hf_token,
        repo_type="model",
        commit_message=(
            f"Ronda {cfg.ronda}: step-{step} | {epochs} epochs | QWK={qwk}"
        ),
    )
    print("Pesos subidos.")

    # Subir metadatos
    meta_path = Path(cfg.metadata_path)
    if meta_path.exists():
        upload_file(
            path_or_fileobj=str(meta_path),
            path_in_repo="training_metadata.json",
            repo_id=repo_id,
            token=hf_token,
            repo_type="model",
            commit_message="Metadatos de entrenamiento",
        )
        print("Metadatos subidos.")

    # Resumen
    sep = "=" * 60
    print(f"\n{sep}")
    print(f"  SUBIDO : https://huggingface.co/{repo_id}")
    print(f"  Step   : {step}  |  Epochs: {epochs}  |  QWK: {qwk}")
    print(f"{sep}")
    print("\nRONDA 2 — pon esto en CFG del notebook:")
    print(f'  CFG["resume_from_checkpoint"] = "hf://{repo_id}"')
    print( '  CFG["round"]         = 2')
    print( '  CFG["learning_rate"] = 1e-4')


if __name__ == "__main__":
    # Ignora argumentos del kernel de Jupyter si los hay
    sys.argv = sys.argv[:1]

    main(Config())
