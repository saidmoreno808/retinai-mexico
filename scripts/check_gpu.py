"""
RetinAI México v2 — Verificación de GPU y entorno.

Ejecutar: python scripts/check_gpu.py

Hardware esperado:
  - Local: NVIDIA RTX 3060 6GB (demo, inferencia INT4, testing)
  - Kaggle: 2x NVIDIA T4 16GB (fine-tuning, evaluación)
"""

import sys
import platform


def check_gpu():
    """Verifica disponibilidad de CUDA y GPU."""
    print("=" * 60)
    print("🏥 RetinAI México v2 — Verificación del Entorno")
    print("=" * 60)

    # Sistema
    print(f"\n📌 Sistema: {platform.system()} {platform.release()}")
    print(f"📌 Python: {sys.version}")

    # PyTorch
    try:
        import torch

        print(f"📌 PyTorch: {torch.__version__}")
        print(f"📌 CUDA disponible: {torch.cuda.is_available()}")

        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            vram_gb = getattr(props, "total_memory", getattr(props, "total_mem", 0)) / 1e9
            print(f"✅ GPU: {gpu_name}")
            print(f"✅ VRAM: {vram_gb:.1f} GB")

            if vram_gb < 6:
                print("⚠️  VRAM < 6GB: Solo inferencia con INT4 será posible")
            elif vram_gb < 16:
                print("✅ VRAM suficiente para inferencia local con INT4/INT8")
                print("ℹ️  Fine-tuning se ejecutará en Kaggle (2x T4 16GB)")
            else:
                print("✅ VRAM suficiente para fine-tuning local")

            # Verificar cuántas GPUs hay
            n_gpus = torch.cuda.device_count()
            print(f"📌 GPUs detectadas: {n_gpus}")
            for i in range(n_gpus):
                print(f"   GPU {i}: {torch.cuda.get_device_name(i)}")
        else:
            print("❌ CUDA no disponible — verifica drivers NVIDIA y PyTorch con CUDA")

    except ImportError:
        print("❌ PyTorch no instalado — ejecuta: uv sync")
        return False

    # Transformers
    try:
        import transformers

        print(f"📌 Transformers: {transformers.__version__}")
    except ImportError:
        print("⚠️  Transformers no instalado")

    # bitsandbytes
    try:
        import bitsandbytes

        print(f"📌 bitsandbytes: {bitsandbytes.__version__}")
    except ImportError:
        print("⚠️  bitsandbytes no instalado (necesario para cuantización)")

    # Accelerate
    try:
        import accelerate

        print(f"📌 Accelerate: {accelerate.__version__}")
    except ImportError:
        print("⚠️  Accelerate no instalado")

    print("\n" + "=" * 60)
    print("✅ Verificación completada")
    print("=" * 60)
    return True


if __name__ == "__main__":
    check_gpu()
