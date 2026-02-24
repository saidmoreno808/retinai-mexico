"""
Verificación de modelos locales para RetinAI México v2.

Verifica la presencia y tamaño de los modelos descargados localmente.
No requiere imports de torch/transformers — puede correr en cualquier entorno.

Uso:
    python scripts/verify_downloads.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

# Modelos requeridos y sus archivos esperados
_LOCAL_MODELS = {
    "MedSigLIP": {
        "path": "models/medsiglip",
        "required": ["config.json"],
        "optional": ["model.safetensors", "pytorch_model.bin"],
        "min_size_mb": 100,
        "download_cmd": "huggingface-cli download google/siglip-so400m-patch14-384 --local-dir models/medsiglip",
        "notes": "~3.3 GB — usa google/siglip-so400m-patch14-384",
    },
    "MedGemma-4B": {
        "path": "models/medgemma-4b",
        "required": ["config.json"],
        "optional": ["model.safetensors", "pytorch_model.bin"],
        "min_size_mb": 100,
        "download_cmd": "huggingface-cli download google/medgemma-4b --local-dir models/medgemma-4b",
        "notes": "~8 GB completo — requiere HF_TOKEN con acceso a MedGemma",
    },
    "MedASR": {
        "path": "models/medasr",
        "required": ["config.json"],
        "optional": ["model.safetensors", "pytorch_model.bin"],
        "min_size_mb": 50,
        "download_cmd": "huggingface-cli download google/medasr --local-dir models/medasr",
        "notes": "~1.1 GB — modelo GATED, requiere acceso aprobado en HuggingFace",
    },
    "MedGemma-finetuned (R1)": {
        "path": "models/medgemma-finetuned",
        "required": [],
        "optional": ["adapter_model.safetensors", "adapter_config.json"],
        "min_size_mb": 1,
        "download_cmd": (
            "python scripts/hf_upload.py --download "
            "--repo 808Tecnologia/retinai-medgemma-r1-checkpoint "
            "--local-dir models/medgemma-finetuned"
        ),
        "notes": "Checkpoint Ronda 1 — QWK 0.8369. Descarga desde HuggingFace Hub.",
    },
}

_GREEN = "\033[92m"
_YELLOW = "\033[93m"
_RED = "\033[91m"
_RESET = "\033[0m"
_BOLD = "\033[1m"


def _dir_size_mb(path: Path) -> float:
    """Tamaño total de un directorio en MB."""
    total = 0
    try:
        for f in path.rglob("*"):
            if f.is_file():
                total += f.stat().st_size
    except PermissionError:
        pass
    return total / (1024 ** 2)


def verify_models(base_dir: str = ".") -> dict:
    """
    Verifica todos los modelos locales.

    Args:
        base_dir: Directorio raíz del proyecto.

    Returns:
        Diccionario {nombre: {found, size_mb, status, missing_files}}.
    """
    base = Path(base_dir)
    results = {}

    for name, info in _LOCAL_MODELS.items():
        model_path = base / info["path"]
        result = {
            "found": False,
            "size_mb": 0.0,
            "status": "missing",
            "missing_files": [],
            "has_weights": False,
        }

        if model_path.exists():
            result["found"] = True
            result["size_mb"] = round(_dir_size_mb(model_path), 1)

            # Verificar archivos requeridos
            for req_file in info["required"]:
                if not (model_path / req_file).exists():
                    result["missing_files"].append(req_file)

            # Verificar si tiene al menos un archivo de pesos
            result["has_weights"] = any(
                (model_path / opt).exists() for opt in info["optional"]
            )

            if result["missing_files"]:
                result["status"] = "incomplete"
            elif result["size_mb"] < info["min_size_mb"] and info["min_size_mb"] > 1:
                result["status"] = "incomplete"
            else:
                result["status"] = "ok" if result["has_weights"] else "no_weights"
        else:
            result["status"] = "missing"

        results[name] = result

    return results


def print_report(results: dict, base_dir: str = ".") -> None:
    """Imprime reporte legible en consola."""
    base = Path(base_dir)
    print(f"\n{_BOLD}RetinAI México v2 — Verificacion de Modelos Locales{_RESET}")
    print("=" * 60)

    ok_count = 0
    warn_count = 0
    missing_count = 0

    for name, result in results.items():
        info = _LOCAL_MODELS[name]
        status = result["status"]

        if status == "ok":
            icon = f"{_GREEN}OK{_RESET}"
            ok_count += 1
        elif status == "no_weights":
            icon = f"{_YELLOW}SIN PESOS{_RESET}"
            warn_count += 1
        elif status == "incomplete":
            icon = f"{_YELLOW}INCOMPLETO{_RESET}"
            warn_count += 1
        else:
            icon = f"{_RED}FALTANTE{_RESET}"
            missing_count += 1

        size_str = f"{result['size_mb']:.0f} MB" if result["found"] else "—"
        print(f"\n  [{icon}] {_BOLD}{name}{_RESET}")
        print(f"         Ruta  : {info['path']}")
        print(f"         Tamano: {size_str}")
        print(f"         Nota  : {info['notes']}")

        if result["missing_files"]:
            print(f"         Faltan: {', '.join(result['missing_files'])}")

        if status in ("missing", "incomplete", "no_weights"):
            print(f"         Cmd   : {info['download_cmd']}")

    print("\n" + "=" * 60)
    print(f"  Resumen: {ok_count} OK | {warn_count} advertencias | {missing_count} faltantes")

    if missing_count == 0 and warn_count == 0:
        print(f"  {_GREEN}Todos los modelos estan disponibles.{_RESET}")
    elif missing_count > 0:
        print(f"  {_RED}Ejecuta los comandos anteriores para descargar los modelos faltantes.{_RESET}")
    else:
        print(f"  {_YELLOW}Algunos modelos estan incompletos. El sistema funcionara en modo demo.{_RESET}")
    print()


if __name__ == "__main__":
    # Detectar directorio raíz del proyecto
    script_dir = Path(__file__).parent
    project_root = script_dir.parent

    results = verify_models(base_dir=str(project_root))
    print_report(results, base_dir=str(project_root))

    # Exit code: 0 si todo OK, 1 si hay faltantes
    has_missing = any(r["status"] == "missing" for r in results.values())
    sys.exit(1 if has_missing else 0)
