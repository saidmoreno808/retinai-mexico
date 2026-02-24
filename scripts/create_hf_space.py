"""
create_hf_space.py — Crea y despliega el Space de Gradio en HuggingFace.
=========================================================================

USO:
    python scripts/create_hf_space.py \\
        --space_repo tu_usuario/retinai-mexico \\
        --hf_token hf_xxx \\
        --model_repo tu_usuario/retinai-medgemma-dr-mexico

    O con variables de entorno:
        HF_TOKEN=hf_xxx python scripts/create_hf_space.py

PASOS QUE REALIZA:
    1. Crea el repositorio de tipo "space" en HF Hub
    2. Sube los archivos de spaces/ (app.py, requirements.txt, README.md)
    3. Copia la imagen de prueba (test_retina.png)
    4. Configura secrets (HF_TOKEN, HF_MODEL_REPO) en el Space
    5. Muestra la URL del Space
"""
import argparse
import os
import sys
import shutil
from pathlib import Path
from datetime import datetime


# ─────────────────────────────────────────────────────────────
# FUNCIONES
# ─────────────────────────────────────────────────────────────

def create_space_repo(space_repo: str, hf_token: str, private: bool = False) -> str:
    """Crea el repositorio del Space en HF Hub."""
    from huggingface_hub import create_repo

    print(f"\n🔧 Creando Space: {space_repo}")
    try:
        repo_url = create_repo(
            repo_id=space_repo,
            token=hf_token,
            repo_type="space",
            space_sdk="gradio",
            private=private,
            exist_ok=True,
        )
        print(f"✅ Space creado/verificado: {repo_url}")
        return str(repo_url)
    except Exception as e:
        print(f"⚠️ create_repo: {e}")
        return f"https://huggingface.co/spaces/{space_repo}"


def upload_space_files(
    space_repo: str,
    hf_token: str,
    project_root: Path,
    model_repo: str,
) -> None:
    """Upload Docker Space build context to HF Hub (React + FastAPI)."""
    from huggingface_hub import HfApi

    api = HfApi(token=hf_token)
    spaces_dir = project_root / "spaces"

    # 1. Upload Space-specific README (sdk: docker metadata) first
    for fname in ("README.md", "Dockerfile"):
        src = spaces_dir / fname
        if not src.exists():
            print(f"   WARNING: {src} not found")
            continue
        try:
            api.upload_file(
                path_or_fileobj=str(src),
                path_in_repo=fname,
                repo_id=space_repo, repo_type="space",
                token=hf_token,
                commit_message=f"Add {fname}",
            )
            print(f"   OK spaces/{fname} -> {fname}")
        except Exception as e:
            print(f"   ERROR uploading {fname}: {e}")

    # 2. Upload the Docker build context (src/, app/, frontend/, pyproject.toml)
    # Exclude heavy / sensitive paths AND root files overridden by spaces/
    ignore = [
        "*.pyc", "__pycache__", ".git/*", ".venv/*", "venv/*",
        "models/*", "data/raw/*", "data/processed/*",
        ".env", ".env.example",
        "frontend/node_modules/*",
        "spaces/*",          # already handled above
        "notebooks/*",       # not needed for runtime
        "results/*",
        "*.db", "*.log",
        "fix_02b.py", "patch_02b_benchmark.py", "verify_02b*.py",
        ".claude/*",
        # These root files must NOT overwrite the spaces/ versions:
        "README.md",
        "Dockerfile",
        "CLAUDE.md",
        "claude_desktop_config.json",
        ".gitignore",
    ]

    print(f"\n   Uploading project build context (src/, app/, frontend/)...")
    try:
        api.upload_folder(
            folder_path=str(project_root),
            repo_id=space_repo,
            repo_type="space",
            token=hf_token,
            commit_message="Upload Docker build context",
            ignore_patterns=ignore,
        )
        print("   OK project uploaded")
    except Exception as e:
        print(f"   ERROR: {e}")

    # 3. Re-upload Space-specific files AFTER upload_folder (ensures they are not overwritten)
    print("\n   Re-uploading Space-specific files (README, Dockerfile)...")
    for fname in ("README.md", "Dockerfile"):
        src = spaces_dir / fname
        if not src.exists():
            continue
        try:
            api.upload_file(
                path_or_fileobj=str(src),
                path_in_repo=fname,
                repo_id=space_repo, repo_type="space",
                token=hf_token,
                commit_message=f"Restore Space {fname}",
            )
            print(f"   OK spaces/{fname} -> {fname} (final)")
        except Exception as e:
            print(f"   ERROR re-uploading {fname}: {e}")




def configure_space_secrets(
    space_repo: str,
    hf_token: str,
    model_repo: str = None,
) -> None:
    """
    Configura secrets en el Space.

    NOTA: La API de secrets de HF Spaces es solo para cuentas Pro o Teams.
    Para cuentas básicas, se deben configurar manualmente en:
    https://huggingface.co/spaces/{space_repo}/settings
    """
    from huggingface_hub import HfApi

    api = HfApi(token=hf_token)

    # Intentar configurar secrets via API (requiere pro)
    secrets_to_set = {
        "HF_TOKEN": hf_token,
    }
    if model_repo:
        secrets_to_set["SIGLIP_MODEL"] = "google/siglip-so400m-patch14-384"
        secrets_to_set["HF_MODEL_REPO"] = model_repo

    print(f"\n🔐 Configurando secrets del Space...")

    try:
        for secret_name, secret_value in secrets_to_set.items():
            try:
                api.add_space_secret(
                    repo_id=space_repo,
                    key=secret_name,
                    value=secret_value,
                )
                print(f"   ✅ Secret '{secret_name}' configurado")
            except Exception as e:
                print(f"   ⚠️ '{secret_name}' (manual requerido): {e}")
    except AttributeError:
        print("   ⚠️ API de secrets no disponible en esta versión de huggingface_hub")
        print("   → Configura los secrets manualmente en HF Space Settings")

    print(f"\n   💡 Secrets manuales requeridos:")
    print(f"      → https://huggingface.co/spaces/{space_repo}/settings")
    for k in secrets_to_set:
        print(f"      - {k}")


def wait_for_space_ready(space_repo: str, hf_token: str, timeout: int = 120) -> bool:
    """Espera hasta que el Space esté listo (running)."""
    import time
    from huggingface_hub import HfApi

    api = HfApi(token=hf_token)
    space_url = f"https://huggingface.co/spaces/{space_repo}"

    print(f"\n⏳ Esperando que el Space arranque (máx {timeout}s)...")
    start = datetime.now()

    for i in range(timeout // 5):
        try:
            info = api.get_space_runtime(repo_id=space_repo)
            stage = getattr(info, "stage", "UNKNOWN")
            print(f"   [{i*5:3d}s] Estado: {stage}")

            if stage == "RUNNING":
                elapsed = (datetime.now() - start).seconds
                print(f"\n✅ Space en línea ({elapsed}s)")
                print(f"   🔗 {space_url}")
                return True
            elif stage in ("BUILD_ERROR", "RUNTIME_ERROR"):
                print(f"\n❌ Error en el Space: {stage}")
                print(f"   Revisa los logs en: {space_url}")
                return False
        except Exception as e:
            print(f"   [{i*5:3d}s] Esperando... ({e})")
        time.sleep(5)

    print(f"\n⚠️ Timeout esperando el Space. Revisa manualmente: {space_url}")
    return False


def print_summary(space_repo: str, model_repo: str) -> None:
    """Muestra resumen final con links útiles."""
    space_url = f"https://huggingface.co/spaces/{space_repo}"
    model_url = f"https://huggingface.co/{model_repo}" if model_repo else "N/A"

    print("\n" + "=" * 60)
    print("🎉 ¡RetinAI México v2 desplegado en HuggingFace!")
    print("=" * 60)
    print(f"\n📋 Links importantes:")
    print(f"   🖥️  Demo:  {space_url}")
    print(f"   🤗  Modelo: {model_url}")
    print(f"\n📹 Para el video de demo:")
    print(f"   1. Abre {space_url}")
    print(f"   2. Espera a que cargue la interfaz React")
    print(f"   3. Muestra el dashboard 'RetinAI Dash'")
    print(f"   4. Ve a 'Tamizaje' y sube test_retina.png")
    print(f"   5. Muestra el análisis interactivo de MedSigLIP/MedGemma")
    print(f"   6. Ve a 'Auditoría NOM-004' para mostrar resultados")
    print(f"   7. Ve a 'FHIR' para mostrar la salida en HL7")
    print(f"\n⏭️  Siguiente paso:")
    print(f"   python scripts/create_submission_notebook.py")
    print("=" * 60)


# ─────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="Crea y despliega el HuggingFace Space de RetinAI México v2",
    )
    parser.add_argument(
        "--space_repo",
        default=os.environ.get("HF_SPACE_REPO", ""),
        help="ID del Space (usuario/nombre-space)",
    )
    parser.add_argument(
        "--hf_token",
        default=os.environ.get("HF_TOKEN", ""),
        help="Token HuggingFace con permisos write",
    )
    parser.add_argument(
        "--model_repo",
        default=os.environ.get("HF_MODEL_REPO", ""),
        help="Repo del modelo fine-tuned (para configurar en el Space)",
    )
    parser.add_argument(
        "--spaces_dir",
        type=Path,
        default=Path("spaces"),
        help="Directorio con los archivos del Space",
    )
    parser.add_argument(
        "--private",
        action="store_true",
        help="Crear el Space como privado",
    )
    parser.add_argument(
        "--no_wait",
        action="store_true",
        help="No esperar a que el Space esté listo",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if not args.hf_token:
        print("❌ ERROR: Se requiere HF_TOKEN (--hf_token o variable de entorno HF_TOKEN)")
        sys.exit(1)
    if not args.space_repo:
        print("❌ ERROR: Se requiere space_repo (--space_repo o HF_SPACE_REPO)")
        sys.exit(1)

    project_root = Path(__file__).parent.parent
    spaces_dir = project_root / args.spaces_dir

    print("=" * 60)
    print("🏥 RetinAI México v2 — Deploy a HuggingFace Spaces")
    print("=" * 60)
    print(f"📁 Archivos Space: {spaces_dir}")
    print(f"🖥️  Space repo:    {args.space_repo}")
    print(f"🤗  Modelo repo:   {args.model_repo or 'No especificado'}")
    print(f"🔒 Privado:        {args.private}")

    if not spaces_dir.exists():
        print(f"❌ Directorio spaces/ no encontrado: {spaces_dir}")
        sys.exit(1)

    # 1. Crear repositorio
    create_space_repo(args.space_repo, args.hf_token, args.private)

    # 2. Subir archivos
    upload_space_files(
        space_repo=args.space_repo,
        hf_token=args.hf_token,
        project_root=project_root,
        model_repo=args.model_repo,
    )

    # 3. Configurar secrets
    configure_space_secrets(args.space_repo, args.hf_token, args.model_repo)

    # 4. Esperar a que esté listo
    if not args.no_wait:
        wait_for_space_ready(args.space_repo, args.hf_token)

    # 5. Resumen
    print_summary(args.space_repo, args.model_repo)


if __name__ == "__main__":
    main()
