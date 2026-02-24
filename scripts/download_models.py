"""
Download all local models for RetinAI México v2.

Models downloaded:
  1. MedSigLIP (~1.2 GB) — Zero-shot screening
  2. MedASR (~600 MB) — Medical speech recognition  
  3. MedGemma 4B (~8 GB) — Vision + text analysis

Usage: python scripts/download_models.py
"""
import os
import sys
from dotenv import load_dotenv
from huggingface_hub import snapshot_download, login

load_dotenv()

TOKEN = os.getenv("HF_TOKEN")
if not TOKEN:
    print("❌ HF_TOKEN not found in .env")
    sys.exit(1)

login(token=TOKEN)

MODELS = [
    {
        "repo_id": "google/siglip-so400m-patch14-384",
        "local_dir": "models/medsiglip",
        "desc": "MedSigLIP (zero-shot screening)",
    },
    {
        "repo_id": "google/medgemma-4b-it",
        "local_dir": "models/medgemma-4b",
        "desc": "MedGemma 4B (vision + text)",
    },
]

def download_all():
    for i, model in enumerate(MODELS, 1):
        print(f"\n{'='*60}")
        print(f"[{i}/{len(MODELS)}] Descargando: {model['desc']}")
        print(f"  Repo: {model['repo_id']}")
        print(f"  Destino: {model['local_dir']}")
        print(f"{'='*60}")
        
        try:
            snapshot_download(
                repo_id=model["repo_id"],
                local_dir=model["local_dir"],
                token=TOKEN,
            )
            print(f"✅ {model['desc']} descargado exitosamente")
        except Exception as e:
            print(f"❌ Error descargando {model['desc']}: {e}")
            print(f"   Puede que necesites aceptar la licencia en:")
            print(f"   https://huggingface.co/{model['repo_id']}")

if __name__ == "__main__":
    download_all()
