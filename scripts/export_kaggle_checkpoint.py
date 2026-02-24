"""
export_kaggle_checkpoint.py — Exporta el checkpoint de Kaggle a HuggingFace Hub.
=================================================================================

EJECUTAR ESTE SCRIPT **EN KAGGLE** (no localmente).

Agrega este script como el último cell de tu notebook de Kaggle para:
  1. Subir el mejor checkpoint a HF Hub automáticamente al terminar
  2. Verificar que la subida fue exitosa

USO EN KAGGLE NOTEBOOK (cell al final):
    import subprocess
    subprocess.run(["pip", "install", "huggingface_hub"], check=True)

    import os
    os.environ["HF_TOKEN"] = "hf_xxx"  # o usar Kaggle Secrets
    os.environ["HF_MODEL_REPO"] = "saidmoreno/retinai-medgemma-dr-mexico"

    exec(open("/kaggle/input/retinai-scripts/export_kaggle_checkpoint.py").read())
    export_best_checkpoint()
"""
import os
import json
import glob
from pathlib import Path
from datetime import datetime


def find_best_checkpoint(output_dir: str = "/kaggle/working") -> Path:
    """
    Encuentra el mejor checkpoint en el directorio de trabajo de Kaggle.

    Busca en orden de prioridad:
    1. best_model/ (directorio explícito del mejor modelo)
    2. checkpoint con mayor número de steps
    3. El directorio output_dir completo como fallback
    """
    output_path = Path(output_dir)

    # Prioridad 1: best_model explícito
    best_dir = output_path / "best_model"
    if best_dir.exists() and any(best_dir.iterdir()):
        print(f"✅ Encontrado best_model: {best_dir}")
        return best_dir

    # Prioridad 2: checkpoint con mayor número
    checkpoints = sorted(
        [d for d in output_path.glob("checkpoint-*") if d.is_dir()],
        key=lambda d: int(d.name.split("-")[-1]),
        reverse=True,
    )
    if checkpoints:
        print(f"✅ Checkpoint más reciente: {checkpoints[0]}")
        return checkpoints[0]

    # Prioridad 3: directorio completo
    print(f"⚠️  Usando directorio completo: {output_path}")
    return output_path


def load_training_metrics(output_dir: str = "/kaggle/working") -> dict:
    """Carga métricas del último entrenamiento."""
    metrics = {}
    metric_files = [
        f"{output_dir}/trainer_state.json",
        f"{output_dir}/best_model/trainer_state.json",
        f"{output_dir}/all_results.json",
        f"{output_dir}/metrics.json",
    ]

    for mf in metric_files:
        if os.path.exists(mf):
            with open(mf) as f:
                data = json.load(f)
            # Extraer métricas finales
            if "best_metric" in data:
                metrics["best_metric"] = data["best_metric"]
            if "log_history" in data and data["log_history"]:
                last = data["log_history"][-1]
                metrics.update({
                    k: round(v, 4) for k, v in last.items()
                    if k in ["eval_loss", "eval_kappa", "eval_accuracy",
                             "train_loss", "epoch", "step"]
                })
            print(f"📊 Métricas cargadas desde: {mf}")
            break

    if not metrics:
        print("⚠️  No se encontraron métricas de entrenamiento")

    return metrics


def export_best_checkpoint(
    output_dir: str = "/kaggle/working",
    repo_id: str = None,
    hf_token: str = None,
    commit_message: str = None,
) -> str:
    """
    Exporta el mejor checkpoint de Kaggle a HuggingFace Hub.

    Args:
        output_dir: Directorio de trabajo de Kaggle
        repo_id: ID del repositorio HF (user/repo-name)
        hf_token: Token de HuggingFace con permisos write
        commit_message: Mensaje personalizado del commit

    Returns:
        URL del repositorio en HF Hub
    """
    from huggingface_hub import HfApi, create_repo, upload_folder

    # Resolver credenciales
    hf_token = hf_token or os.environ.get("HF_TOKEN", "")
    repo_id  = repo_id  or os.environ.get("HF_MODEL_REPO", "")

    if not hf_token:
        raise ValueError("❌ HF_TOKEN no configurado. Usa Kaggle Secrets o pasa --hf_token.")
    if not repo_id:
        raise ValueError("❌ HF_MODEL_REPO no configurado. Usa Kaggle Secrets o pasa repo_id.")

    print("=" * 60)
    print("📤 Exportando checkpoint a HuggingFace Hub (desde Kaggle)")
    print("=" * 60)

    # 1. Encontrar mejor checkpoint
    checkpoint_dir = find_best_checkpoint(output_dir)

    # 2. Cargar métricas
    metrics = load_training_metrics(output_dir)
    if metrics:
        print(f"📊 Métricas finales: {metrics}")

    # 3. Guardar métricas en el checkpoint
    metrics_path = checkpoint_dir / "kaggle_metrics.json"
    metrics_path.write_text(json.dumps({
        "training_metrics": metrics,
        "exported_at": datetime.now().isoformat(),
        "kaggle_output_dir": output_dir,
        "checkpoint_dir": str(checkpoint_dir),
    }, indent=2))

    # 4. Crear repositorio en HF (si no existe)
    api = HfApi(token=hf_token)
    try:
        create_repo(
            repo_id=repo_id,
            token=hf_token,
            repo_type="model",
            exist_ok=True,
            private=False,
        )
        print(f"✅ Repositorio: https://huggingface.co/{repo_id}")
    except Exception as e:
        print(f"⚠️  create_repo: {e}")

    # 5. Commit message automático con métricas
    if not commit_message:
        kappa = metrics.get("eval_kappa", metrics.get("best_metric", "?"))
        epoch = metrics.get("epoch", "?")
        commit_message = (
            f"Kaggle export — epoch={epoch}, kappa={kappa} | "
            f"{datetime.now().strftime('%Y-%m-%d %H:%M')}"
        )

    # 6. Subir carpeta completa
    print(f"\n⏫ Subiendo {checkpoint_dir} → {repo_id}")
    upload_folder(
        folder_path=str(checkpoint_dir),
        repo_id=repo_id,
        repo_type="model",
        token=hf_token,
        commit_message=commit_message,
        ignore_patterns=["*.tmp", "__pycache__", "*.pyc", "optimizer.pt"],
    )

    model_url = f"https://huggingface.co/{repo_id}"
    print(f"\n✅ Checkpoint exportado exitosamente!")
    print(f"   🔗 {model_url}")

    return model_url


# ─────────────────────────────────────────────────────────────
# Si se ejecuta como script independiente (en Kaggle)
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Exporta checkpoint de Kaggle a HF Hub")
    parser.add_argument("--output_dir", default="/kaggle/working")
    parser.add_argument("--repo_id", default=os.environ.get("HF_MODEL_REPO", ""))
    parser.add_argument("--hf_token", default=os.environ.get("HF_TOKEN", ""))
    args = parser.parse_args()

    url = export_best_checkpoint(
        output_dir=args.output_dir,
        repo_id=args.repo_id,
        hf_token=args.hf_token,
    )
    print(f"\n🎉 Listo: {url}")
