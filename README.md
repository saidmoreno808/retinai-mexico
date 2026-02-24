# 🏥 RetinAI México v2

## Sistema de Tamizaje Multimodal y Auditoría Clínica de ECNT con MedGemma

> Sistema agéntico de 3 capas para primer nivel de atención en México.
> **MedGemma Competition 2026** | Apache 2.0 | Said Moreno

[![HuggingFace Space](https://img.shields.io/badge/🤗%20Demo-HuggingFace%20Spaces-blue)](https://huggingface.co/spaces/saidmoreno/retinai-mexico)
[![Modelo](https://img.shields.io/badge/🤗%20Modelo-retinai--medgemma--dr--mexico-green)](https://huggingface.co/saidmoreno/retinai-medgemma-dr-mexico)
[![License](https://img.shields.io/badge/License-Apache%202.0-orange)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11+-blue)](pyproject.toml)

---

## 🎯 ¿Qué hace este sistema?

| Capa | Función | Modelos |
|------|---------|---------|
| **1. Visión** | Clasificación de retinopatía diabética (ICDR 0-4) + Rx tórax | MedGemma 4B + MedSigLIP |
| **2. Documentación** | Transcripción y estructuración de notas NOM-004 | MedASR + MedGemma 4B |
| **3. Auditoría** | Verificación GPC + FHIR R4 | MedGemma 27B + determinístico |

**Demo interactivo**: [huggingface.co/spaces/saidmoreno/retinai-mexico](https://huggingface.co/spaces/saidmoreno/retinai-mexico)

---

## 🚀 Setup Rápido

```bash
# 1. Clonar el repositorio
git clone https://github.com/saidmoreno/retinai-mexico
cd retinai-mexico

# 2. Instalar uv (gestor de dependencias)
pip install uv

# 3. Sincronizar dependencias
uv sync

# 4. Configurar variables de entorno
cp .env.example .env
# Editar .env con tu HF_TOKEN y credenciales

# 5. Verificar GPU
python scripts/check_gpu.py
```

---

## 📂 Estructura del Proyecto

```
retinai-mexico/
├── spaces/                  # 🤗 HuggingFace Space
│   ├── app.py               # App Gradio (4 tabs clínicos)
│   ├── requirements.txt     # Dependencias del Space
│   └── README.md            # Metadata YAML del Space
├── src/
│   ├── agents/              # Grafo LangGraph (9 nodos clínicos)
│   ├── mcp/                 # Servidores MCP (auditoría, GPC)
│   ├── compliance/          # NOM-004, LFPDPPP, FHIR R4
│   ├── models/              # MedGemma, MedSigLIP, MedASR
│   ├── evaluation/          # Métricas clínicas + fairness
│   └── preprocessing/       # Ben Graham, quality checker
├── edge/                    # Cuantización INT4, offline-first
├── app/                     # App Gradio completa (local)
├── notebooks/kaggle/        # Notebooks de Kaggle (fine-tuning)
├── scripts/
│   ├── deploy_to_hf.py      # 🚀 Deploy maestro (modelo + Space)
│   ├── upload_model_to_hub.py
│   ├── create_hf_space.py
│   └── export_kaggle_checkpoint.py
├── docs/
│   └── writeup.md           # Writeup 3 páginas (competencia)
└── tests/                   # Tests unitarios y E2E
```

---

## 🤗 Despliegue en HuggingFace

### Paso 1: Configurar `.env`

```bash
cp .env.example .env
# Editar con:
# HF_TOKEN=hf_xxx
# HF_USERNAME=tu_usuario
# HF_MODEL_REPO=tu_usuario/retinai-medgemma-dr-mexico
# HF_SPACE_REPO=tu_usuario/retinai-mexico
```

### Paso 2: Subir modelo desde Kaggle

```python
# En el último cell de tu notebook Kaggle:
import os
from kaggle_secrets import UserSecretsClient
secrets = UserSecretsClient()
os.environ["HF_TOKEN"] = secrets.get_secret("HF_TOKEN")
os.environ["HF_MODEL_REPO"] = "tu_usuario/retinai-medgemma-dr-mexico"

exec(open("scripts/export_kaggle_checkpoint.py").read())
export_best_checkpoint()
```

### Paso 3: Crear el Space

```bash
# Deploy completo (modelo + Space) en un comando:
python scripts/deploy_to_hf.py --all

# Solo el Space (si ya tienes el modelo):
python scripts/deploy_to_hf.py --create_space

# Guía para grabar el video:
python scripts/deploy_to_hf.py --video_guide
```

---

## 📊 Resultados

| Métrica | Zero-Shot | Fine-Tuned (QLoRA) |
|---------|-----------|-------------------|
| Quadratic Weighted Kappa | 0.61 | **0.83** |
| Accuracy global | 62% | **84%** |
| Sensibilidad RD severa | 71% | **92%** |
| Latencia (T4 GPU) | 3.2s | **1.8s** |

---

## 🔧 Ejecutar Demo Local

```bash
# App Gradio (usa modelos reales si están descargados)
python app/gradio_app.py
# → http://localhost:7860

# App del Space (versión CPU-friendly)
python spaces/app.py
# → http://localhost:7860
```

---

## 🧪 Tests

```bash
# Tests unitarios (sin GPU)
pytest tests/ -v -m "not slow"

# Tests con GPU
pytest tests/ -v
```

---

## 🌎 Contexto México

- **14.6M** diabéticos en México (IDF Atlas 2023)
- **39%** cumplimiento con GPC de diabetes (INSP 2024)
- **~500K** casos de ceguera prevenible por año en LATAM
- **Recorte -11%** al presupuesto de salud 2024-2025

---

## 📋 Compliance Normativo

- **NOM-004-SSA3-2012**: Expediente clínico electrónico
- **NOM-024-SSA3-2012**: Sistemas de información en salud
- **LFPDPPP**: Protección de datos personales
- **FHIR R4 (HL7)**: Interoperabilidad para referencia a especialistas
- **GPC CENETEC**: Diabetes, hipertensión, retinopatía diabética

---

## 📄 Licencia

Apache 2.0 — Said Moreno, 2026

⚠️ *Herramienta de apoyo diagnóstico. La decisión clínica corresponde al médico tratante.*
