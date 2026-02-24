import json, os                                                                                                                                                                
from pathlib import Path                                                                                                                                                         from huggingface_hub import HfApi, create_repo, upload_folder, upload_file                                                                                                     
from kaggle_secrets import UserSecretsClient                                                                                                                                   

# ── Config ────────────────────────────────────────────────────────────────────
REPO_NAME      = "retinai-medgemma-r1-checkpoint"
CHECKPOINT_DIR = "/kaggle/working/checkpoints"
METADATA_PATH  = "/kaggle/working/training_metadata.json"
ROUND          = 1
PRIVATE        = True

  # ── Token ─────────────────────────────────────────────────────────────────────
  hf_token = UserSecretsClient().get_secret("HF_TOKEN")
  api      = HfApi(token=hf_token)
  username = api.whoami()["name"]
  repo_id  = f"{username}/{REPO_NAME}"
  print(f"Usuario: {username}")
  print(f"Repo:    https://huggingface.co/{repo_id}")

  # ── Crear repo en HF ──────────────────────────────────────────────────────────
  create_repo(repo_id, token=hf_token, repo_type="model",
              exist_ok=True, private=PRIVATE)
  print("Repo: OK")

  # ── Encontrar checkpoint ──────────────────────────────────────────────────────
  checkpoints = sorted(
      [d for d in Path(CHECKPOINT_DIR).glob("checkpoint-*") if d.is_dir()],
      key=lambda p: int(p.name.split("-")[1]),
  )
  if not checkpoints:
      raise FileNotFoundError(f"No hay checkpoints en {CHECKPOINT_DIR}")

  upload_dir = str(checkpoints[-1])
  size_mb = sum(f.stat().st_size for f in Path(upload_dir).rglob("*") if f.is_file()) / 1e6
  print(f"Checkpoint: {upload_dir}")
  print(f"Tamanio:    {size_mb:.1f} MB")

  # ── Cargar metadata ───────────────────────────────────────────────────────────
  metadata = {}
  if Path(METADATA_PATH).exists():
      metadata = json.loads(Path(METADATA_PATH).read_text())
  step   = metadata.get("global_step", "?")
  epochs = metadata.get("estimated_epoch_completed", "?")
  qwk    = metadata.get("val_qwk_round1", "N/A")

  # ── Subir checkpoint (directo Kaggle → HuggingFace) ───────────────────────────
  print(f"\nSubiendo {size_mb:.0f}MB a HuggingFace... (puede tomar varios minutos)")
  upload_folder(
      folder_path=upload_dir,
      repo_id=repo_id,
      token=hf_token,
      repo_type="model",
      commit_message=f"Ronda {ROUND}: step-{step} | {epochs} epochs | QWK={qwk}",
  )
  print("Checkpoint subido.")

  # ── Subir metadata ────────────────────────────────────────────────────────────
  if Path(METADATA_PATH).exists():
      upload_file(path_or_fileobj=METADATA_PATH,
                  path_in_repo="training_metadata.json",
                  repo_id=repo_id, token=hf_token, repo_type="model",
                  commit_message="Training metadata")
      print("Metadata subida.")

  # ── Resultado ─────────────────────────────────────────────────────────────────
  print(f"\n{'='*55}")
  print(f"SUBIDO: https://huggingface.co/{repo_id}")
  print(f"  Step: {step} | Epochs: {epochs} | QWK: {qwk}")
  print(f"{'='*55}")
  print(f'\nRONDA 2 — pon en CFG del notebook:')
  print(f'  CFG["resume_from_checkpoint"] = "hf://{repo_id}"')
  print(f'  CFG["round"] = 2')
  print(f'  CFG["learning_rate"] = 1e-4')