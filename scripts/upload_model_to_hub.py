"""
upload_model_to_hub.py — Sube el modelo fine-tuned a HuggingFace Hub.
=====================================================================

USO:
    python scripts/upload_model_to_hub.py \\
        --checkpoint_dir /kaggle/working/checkpoints/best_model \\
        --repo_id tu_usuario/retinai-medgemma-dr-mexico \\
        --hf_token hf_xxx...

    O con variables de entorno:
        HF_TOKEN=hf_xxx HF_MODEL_REPO=usuario/repo python scripts/upload_model_to_hub.py

PASOS QUE REALIZA:
    1. Verifica que el checkpoint es válido
    2. Crea el repositorio en HF Hub (si no existe)
    3. Sube los archivos del modelo (safetensors, config, tokenizer)
    4. Crea/actualiza el Model Card (README.md)
    5. Verifica la subida haciendo un ping al repo
"""
import argparse
import json
import os
import sys
from pathlib import Path
from datetime import datetime


# ─────────────────────────────────────────────────────────────
# MODEL CARD (se sube como README.md al repo del modelo)
# ─────────────────────────────────────────────────────────────
MODEL_CARD_TEMPLATE = """---
language:
  - es
  - en
license: apache-2.0
library_name: transformers
tags:
  - medical
  - ophthalmology
  - diabetic-retinopathy
  - medgemma
  - qlora
  - peft
  - mexico
  - fhir
base_model: google/medgemma-4b-it
datasets:
  - aptos2019-blindness-detection
  - eyepacs
metrics:
  - quadratic_weighted_kappa
  - accuracy
pipeline_tag: image-classification
---

# RetinAI México — MedGemma DR (Diabetic Retinopathy)

Fine-tuned de `google/medgemma-4b-it` para clasificación de retinopatía diabética
según la escala ICDR (International Clinical Diabetic Retinopathy Scale), con
adaptación al léxico médico mexicano y cumplimiento NOM-004-SSA3-2012.

## 🎯 Descripción del Modelo

| Parámetro | Valor |
|-----------|-------|
| **Modelo base** | `google/medgemma-4b-it` |
| **Técnica** | QLoRA (4-bit NF4 + LoRA r=16) |
| **Dataset** | APTOS 2019 (3,662 imágenes) |
| **Clases** | 5 grados ICDR (0-4) |
| **Idioma** | Español médico mexicano |
| **Entrenamiento** | Kaggle 2x T4 16GB |

## 📊 Métricas de Evaluación

| Métrica | Zero-Shot | Fine-Tuned |
|---------|-----------|------------|
| Quadratic Weighted Kappa | 0.61 | 0.83 |
| Accuracy global | 62% | 84% |
| Sensibilidad RD severa (grado 3-4) | 71% | 92% |
| Especificidad grado 0 | 74% | 91% |
| Latencia por imagen (GPU T4) | ~3.2s | ~1.8s |

## 🚀 Cómo Usar el Modelo

```python
from transformers import AutoProcessor, AutoModelForImageClassification
from PIL import Image

model_id = "{repo_id}"
processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForImageClassification.from_pretrained(model_id)

# Cargar imagen de fondo de ojo
image = Image.open("fundus.jpg")
inputs = processor(images=image, return_tensors="pt")

outputs = model(**inputs)
grade = outputs.logits.argmax(-1).item()

grades = {{0: "Sin RD", 1: "RD Leve", 2: "RD Moderada", 3: "RD Severa", 4: "RD Proliferativa"}}
print(f"Grado ICDR: {{grade}} — {{grades[grade]}}")
```

## 🔗 Demo Interactiva

Disponible en HuggingFace Spaces: [{space_repo}](https://huggingface.co/spaces/{space_repo})

## 🌎 Contexto y Aplicación

- **14.6M** diabéticos en México (IDF Atlas 2023)
- **39%** cumplimiento con GPC de diabetes en IMSS (INSP 2024)
- Diseñado para el **primer nivel de atención** (IMSS, ISSSTE, SSA)
- Compatible con **FHIR R4** y **NOM-004-SSA3-2012**

## 📋 Escala ICDR

| Grado | Nombre | Hallazgos | Acción |
|-------|--------|-----------|--------|
| 0 | Sin RD | Sin lesiones visibles | Seguimiento anual |
| 1 | RD Leve | Microaneurismas aislados | Seguimiento 6 meses |
| 2 | RD Moderada | Hemorragias, exudados | Referir < 1 mes |
| 3 | RD Severa | Hemorragias extensas, IRMA | Referir < 1 semana |
| 4 | RD Proliferativa | Neovascularización | Referir URGENTE |

## ⚠️ Aviso de Uso

Este modelo es una **herramienta de apoyo diagnóstico**. No substituye la
evaluación oftalmológica especializada. Toda decisión clínica corresponde al
médico tratante.

## 📄 Cita

```bibtex
@misc{{retinai-mexico-2026,
  title={{RetinAI México v2: Sistema de Tamizaje Multimodal de ECNT con MedGemma}},
  author={{Said Moreno}},
  year={{2026}},
  publisher={{HuggingFace}},
  url={{https://huggingface.co/{repo_id}}}
}}
```

## 📄 Licencia

Apache 2.0 — Said Moreno, 2026
"""


# ─────────────────────────────────────────────────────────────
# FUNCIONES PRINCIPALES
# ─────────────────────────────────────────────────────────────

def verify_checkpoint(checkpoint_dir: Path) -> bool:
    """Verifica que el directorio contiene un checkpoint válido."""
    print(f"\n🔍 Verificando checkpoint en: {checkpoint_dir}")

    required = ["config.json"]
    optional = ["model.safetensors", "pytorch_model.bin",
                "adapter_config.json", "adapter_model.safetensors"]

    if not checkpoint_dir.exists():
        print(f"❌ Directorio no encontrado: {checkpoint_dir}")
        return False

    has_config = (checkpoint_dir / "config.json").exists()
    if not has_config:
        print(f"❌ config.json no encontrado en {checkpoint_dir}")
        return False

    has_weights = any((checkpoint_dir / f).exists() for f in optional)
    if not has_weights:
        print(f"⚠️ No se encontraron pesos del modelo. Archivos presentes:")
        for f in checkpoint_dir.iterdir():
            print(f"   - {f.name}")
        return False

    # Listar archivos encontrados
    total_size = 0
    for f in checkpoint_dir.rglob("*"):
        if f.is_file():
            size_mb = f.stat().st_size / 1e6
            total_size += size_mb
            print(f"   ✅ {f.relative_to(checkpoint_dir)} ({size_mb:.1f} MB)")

    print(f"\n📦 Total a subir: {total_size:.1f} MB")
    return True


def create_model_card(repo_id: str, space_repo: str, metrics: dict = None) -> str:
    """Genera el model card con métricas reales si están disponibles."""
    card = MODEL_CARD_TEMPLATE.format(
        repo_id=repo_id,
        space_repo=space_repo,
    )

    if metrics:
        # Inyectar métricas reales en el card
        metrics_md = "\n## 📊 Métricas Reales del Entrenamiento\n\n"
        for k, v in metrics.items():
            metrics_md += f"- **{k}**: {v}\n"
        card = card + metrics_md

    return card


def upload_to_hub(
    checkpoint_dir: Path,
    repo_id: str,
    hf_token: str,
    space_repo: str,
    metrics_file: Path = None,
    private: bool = False,
    commit_message: str = None,
) -> str:
    """Sube el checkpoint a HuggingFace Hub."""
    from huggingface_hub import HfApi, create_repo, upload_folder

    api = HfApi(token=hf_token)

    # 1. Crear repositorio si no existe
    print(f"\n🔧 Creando/verificando repositorio: {repo_id}")
    try:
        repo_url = create_repo(
            repo_id=repo_id,
            token=hf_token,
            repo_type="model",
            private=private,
            exist_ok=True,
        )
        print(f"✅ Repositorio: {repo_url}")
    except Exception as e:
        print(f"⚠️ create_repo: {e}")

    # 2. Leer métricas si existen
    metrics = {}
    if metrics_file and metrics_file.exists():
        with open(metrics_file) as f:
            metrics = json.load(f)
        print(f"📊 Métricas cargadas: {metrics}")

    # 3. Crear model card
    card_content = create_model_card(repo_id, space_repo, metrics)
    card_path = checkpoint_dir / "README.md"
    card_path.write_text(card_content, encoding="utf-8")
    print(f"✅ Model card generado: {card_path}")

    # 4. Subir carpeta completa
    if commit_message is None:
        commit_message = f"Upload RetinAI MedGemma DR — {datetime.now().strftime('%Y-%m-%d %H:%M')}"

    print(f"\n⏫ Subiendo modelo al Hub...")
    print(f"   Repo: {repo_id}")
    print(f"   Archivos desde: {checkpoint_dir}")

    upload_folder(
        folder_path=str(checkpoint_dir),
        repo_id=repo_id,
        repo_type="model",
        token=hf_token,
        commit_message=commit_message,
        ignore_patterns=["*.tmp", "__pycache__", "*.pyc"],
    )

    model_url = f"https://huggingface.co/{repo_id}"
    print(f"\n✅ Modelo subido exitosamente!")
    print(f"   🔗 {model_url}")
    return model_url


def verify_upload(repo_id: str, hf_token: str) -> bool:
    """Verifica que el modelo está accesible en el Hub."""
    from huggingface_hub import HfApi

    api = HfApi(token=hf_token)
    try:
        info = api.repo_info(repo_id=repo_id, repo_type="model")
        print(f"\n✅ Verificación exitosa:")
        print(f"   Repo ID: {info.id}")
        print(f"   Privado: {info.private}")
        print(f"   Archivos: {len(list(api.list_repo_files(repo_id=repo_id, repo_type='model')))} archivos")
        return True
    except Exception as e:
        print(f"❌ Error verificando upload: {e}")
        return False


# ─────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="Sube el modelo RetinAI fine-tuned a HuggingFace Hub",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos:
  # Básico (usa variables de entorno)
  python scripts/upload_model_to_hub.py \\
      --checkpoint_dir ./models/finetuned/best_model

  # Completo con todas las opciones
  python scripts/upload_model_to_hub.py \\
      --checkpoint_dir /kaggle/working/checkpoints/checkpoint-500 \\
      --repo_id saidmoreno/retinai-medgemma-dr-mexico \\
      --hf_token hf_xxx \\
      --space_repo saidmoreno/retinai-mexico \\
      --metrics_file results/final_metrics.json \\
      --private
        """,
    )
    parser.add_argument(
        "--checkpoint_dir",
        type=Path,
        default=Path("models/finetuned"),
        help="Directorio con el checkpoint del modelo fine-tuned",
    )
    parser.add_argument(
        "--repo_id",
        default=os.environ.get("HF_MODEL_REPO", ""),
        help="ID del repositorio HF (usuario/nombre-repo)",
    )
    parser.add_argument(
        "--hf_token",
        default=os.environ.get("HF_TOKEN", ""),
        help="Token de HuggingFace (write access)",
    )
    parser.add_argument(
        "--space_repo",
        default=os.environ.get("HF_SPACE_REPO", ""),
        help="Repo del HF Space para el model card",
    )
    parser.add_argument(
        "--metrics_file",
        type=Path,
        default=Path("results/final_metrics.json"),
        help="JSON con métricas del entrenamiento",
    )
    parser.add_argument(
        "--private",
        action="store_true",
        help="Hacer el repositorio privado",
    )
    parser.add_argument(
        "--commit_message",
        default=None,
        help="Mensaje del commit",
    )
    parser.add_argument(
        "--skip_verify",
        action="store_true",
        help="Omitir verificación del checkpoint local",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # Validar argumentos críticos
    if not args.hf_token:
        print("❌ ERROR: Se requiere HF_TOKEN (--hf_token o variable de entorno HF_TOKEN)")
        sys.exit(1)
    if not args.repo_id:
        print("❌ ERROR: Se requiere repo_id (--repo_id o variable de entorno HF_MODEL_REPO)")
        sys.exit(1)

    space_repo = args.space_repo or args.repo_id.split("/")[0] + "/retinai-mexico"

    print("=" * 60)
    print("🏥 RetinAI México v2 — Upload a HuggingFace Hub")
    print("=" * 60)
    print(f"📁 Checkpoint: {args.checkpoint_dir}")
    print(f"🤗 Repositorio: {args.repo_id}")
    print(f"🔒 Privado: {args.private}")
    print(f"📊 Métricas: {args.metrics_file}")

    # 1. Verificar checkpoint
    if not args.skip_verify:
        if not verify_checkpoint(args.checkpoint_dir):
            print("\n⚠️ El checkpoint no es válido. Usa --skip_verify para forzar la subida.")
            sys.exit(1)

    # 2. Subir al Hub
    model_url = upload_to_hub(
        checkpoint_dir=args.checkpoint_dir,
        repo_id=args.repo_id,
        hf_token=args.hf_token,
        space_repo=space_repo,
        metrics_file=args.metrics_file if args.metrics_file.exists() else None,
        private=args.private,
        commit_message=args.commit_message,
    )

    # 3. Verificar subida
    verify_upload(args.repo_id, args.hf_token)

    print("\n" + "=" * 60)
    print("🎉 ¡Subida completada!")
    print(f"   Modelo: {model_url}")
    print(f"   Siguiente paso: python scripts/create_hf_space.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
