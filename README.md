# RetinAI México v2

## Multimodal NCD Screening and Clinical Audit System with MedGemma

> A 3-layer agentic system for primary care in Mexico.
> **MedGemma Competition 2026** | Apache 2.0 | Said Moreno

[![HF Space](https://img.shields.io/badge/🤗%20Demo-HuggingFace%20Spaces-blue)](https://huggingface.co/spaces/808Tecnologia/retinai-mexico)
[![Model](https://img.shields.io/badge/🤗%20Model-retinai--medgemma--r2-green)](https://huggingface.co/808Tecnologia/retinai-medgemma-r2-checkpoint)
[![License](https://img.shields.io/badge/License-Apache%202.0-orange)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11+-blue)](pyproject.toml)
[![Tests](https://img.shields.io/badge/Tests-174%20passing-brightgreen)](#testing)

---

## What does this system do?

| Layer | Function | Models |
|-------|----------|--------|
| **1. Vision** | Diabetic retinopathy grading (ICDR 0–4) + chest X-ray | MedGemma 4B (QLoRA) + MedSigLIP |
| **2. Documentation** | Consultation transcription + structured NOM-004 clinical note | MedASR + MedGemma 4B |
| **3. Audit** | CPG verification + FHIR R4 referral bundle | MedGemma 27B + deterministic engine |

**Live demo**: [huggingface.co/spaces/808Tecnologia/retinai-mexico](https://huggingface.co/spaces/808Tecnologia/retinai-mexico)

---

## Results

| Metric | Zero-Shot (base) | R1 (1.3 epochs) | **R2 (3 epochs)** |
|--------|-----------------|-----------------|-------------------|
| Quadratic Weighted Kappa | ~0.62 | 0.8369 | **0.9002** |
| QWK + threshold optimization | — | — | **0.9112** |
| Overall Accuracy | ~60% | 78.5% | **79.0%** |
| Grade 0 sensitivity (No DR) | — | — | **97.8%** |
| Urgent sensitivity (grade ≥3) | — | — | **83.7%** |

Evaluated on APTOS 2019 validation set (367 images, stratified, TTA 4×).
Full per-grade breakdown with clinical analysis: [`docs/writeup.md`](docs/writeup.md).

---

## Quick Setup

```bash
# 1. Clone the repository
git clone https://github.com/saidmoreno808/retinai-mexico
cd retinai-mexico

# 2. Install uv (dependency manager)
pip install uv

# 3. Sync dependencies
uv sync

# 4. Configure environment variables
cp .env.example .env
# Edit .env and set HF_TOKEN (read access for MedGemma)

# 5. Verify GPU
python scripts/check_gpu.py
```

---

## Project Structure

```
retinai-mexico/
├── src/
│   ├── agents/              # LangGraph graph (10 clinical nodes)
│   ├── mcp/                 # FastMCP servers (clinical audit, CPG)
│   ├── compliance/          # NOM-004, LFPDPPP/ARCO, FHIR R4
│   ├── models/              # MedGemma, MedSigLIP, MedASR, QLoRA
│   ├── evaluation/          # Clinical metrics + fairness (5 dimensions)
│   └── preprocessing/       # Ben Graham, quality checker
├── app/
│   ├── api.py               # FastAPI backend (serves React SPA + REST)
│   └── gradio_app.py        # Standalone Gradio demo (5 tabs)
├── frontend/                # React + Vite + Tailwind PWA
├── edge/                    # INT4 quantization, offline-first, LiteRT
├── spaces/                  # HuggingFace Space (Docker, React + FastAPI)
├── notebooks/kaggle/
│   └── 07_medgemma_qlora_checkpoint.ipynb  # Fine-tuning (QWK=0.9002)
├── docs/
│   ├── writeup.md           # 3-page competition writeup
│   └── video_script.md      # 3-minute video script
├── results/
│   └── benchmark_r2_official.json          # Official R2 benchmark results
└── tests/                   # 174 unit + integration tests
```

---

## Fine-Tuned Model

The model is available on HuggingFace Hub:

```
808Tecnologia/retinai-medgemma-r2-checkpoint
```

QLoRA adapters (47.7 MB) on top of `google/medgemma-1.5-4b-it`.

```python
from transformers import AutoProcessor, Gemma3ForConditionalGeneration
from peft import PeftModel
import torch

BASE = "google/medgemma-1.5-4b-it"
ADAPTER = "808Tecnologia/retinai-medgemma-r2-checkpoint"

processor = AutoProcessor.from_pretrained(BASE, use_fast=True)
base = Gemma3ForConditionalGeneration.from_pretrained(
    BASE, dtype=torch.bfloat16, device_map="auto"  # bfloat16 required — FP16 overflows Gemma3 weights
)
model = PeftModel.from_pretrained(base, ADAPTER, is_trainable=False)
model.eval()
```

> **Important**: always load with `dtype=torch.bfloat16`. FP16 causes weight overflow in Gemma3.

---

## Run Local Demo

```bash
# FastAPI + React SPA (full demo)
python app/api.py
# → http://localhost:8080

# Standalone Gradio demo (CPU-friendly, 5 tabs)
python spaces/app.py
# → http://localhost:7860

# Docker (full stack)
docker compose up
```

---

## Agentic Pipeline

The LangGraph graph (`src/agents/clinical_graph.py`) orchestrates 10 nodes with shared state persisted in SQLite for offline-first operation:

```
START → validate_patient → [analyze_images ∥ transcribe_audio]
      → structure_note → triage → audit_note
      → (fail, attempts < 3) → fix_note → audit_note
      → (fail, 3 attempts)   → human_review → END
      → (pass)               → generate_referral → END
```

The MCP server (`src/mcp/clinical_audit_mcp.py`) exposes 5 clinical tools via FastMCP: NOM-004 compliance check, GPC recommendation, FHIR R4 generation, prescription validation, ICD-10 lookup.

---

## Testing

```bash
# Unit tests (no GPU required)
pytest tests/ -v -m "not slow"

# All tests (includes SigLIP integration, requires model download)
pytest tests/ -v
```

174/174 passing (2 skipped: Streamlit not installed; 1 @slow: SigLIP 3.3 GB).

---

## Mexico Context

- **14.6M** diabetics in Mexico (IDF Atlas 2023)
- **Only 39%** receive the recommended annual DR screening (INSP 2024)
- **~500,000** undetected DR cases per year
- **-11% budget cut** to healthcare 2024–2025

RetinAI México addresses the screening gap at primary care level (IMSS, ISSSTE, SSA) with a system designed for offline-first operation in rural areas with intermittent connectivity.

---

## Regulatory Compliance

| Standard | Description |
|----------|-------------|
| **NOM-004-SSA3-2012** | Electronic clinical record (12 mandatory fields) |
| **NOM-024-SSA3-2012** | Health information systems (CLUES, LOINC) |
| **LFPDPPP / ARCO** | Personal data protection, AES-256-GCM encryption |
| **FHIR R4 (HL7)** | Interoperable referral bundles (CURP as identifier) |
| **GPC CENETEC** | Clinical practice guidelines: DM2, HTN, DR, CKD, obesity |

---

## License

Apache 2.0 — Said Moreno, 2026

> Diagnostic support tool only. Final clinical decisions are the responsibility of the treating physician.
