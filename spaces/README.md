---
title: RetinAI México v2
emoji: 🏥
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: true
license: apache-2.0
short_description: DR screening with MedGemma QLoRA + MedSigLIP (QWK=0.90)
tags:
  - medical
  - ophthalmology
  - diabetic-retinopathy
  - medgemma
  - medsiglip
  - mexico
  - healthcare
  - multimodal
  - langgraph
  - fhir
---

# 🏥 RetinAI México v2

## Multimodal NCD Screening and Clinical Audit System

> A 3-layer agentic system for primary care in Mexico,
> designed to scale to the **14.6 million diabetics** in the country.

### What does this system do?

| Layer | Function | Model |
|-------|----------|-------|
| **1. Vision** | ICDR DR classification (grades 0–4) + rapid screening | MedGemma 4B (QLoRA R2) + MedSigLIP |
| **2. Documentation** | Clinical note audit against NOM-004-SSA3-2012 | Deterministic validator + MedGemma 27B |
| **3. Pipeline** | Clinical triage + FHIR R4 generation | LangGraph 10 nodes |

### 📊 Fine-Tuning Results (APTOS 2019, 367 imgs, TTA 4×)

| Metric | Value |
|--------|-------|
| **Quadratic Weighted Kappa** | **0.9002** (TTA 4×) |
| QWK + threshold optimization | **0.9112** |
| Accuracy | 79.0% |
| Grade 0 sensitivity (negative screening) | **97.8%** |
| Urgent sensitivity (grade ≥3) | **83.7%** |

### 🚀 How to use the demo

1. **Screening Tab**: Upload fundus image → ICDR grade + clinical report
2. **NOM-004 Tab**: Enter consultation data → regulatory compliance score
3. **R2 Results Tab**: Official benchmark metrics + confusion matrix
4. **Pipeline Tab**: Full LangGraph flow with 10 clinical nodes

### 🌎 Mexico Context

- **14.6M** diabetics in Mexico (IDF Atlas 2023)
- **39%** diabetes CPG compliance (INSP 2024)
- **~500K** preventable blindness cases per year
- **-11% budget cut** to healthcare 2024–2025

### 🔒 Compliance

**NOM-004-SSA3-2012** | **NOM-024-SSA3-2012** | **LFPDPPP** | **FHIR R4** | **GPC CENETEC**

### 📦 Fine-Tuned Model

`808Tecnologia/retinai-medgemma-r2-checkpoint` — QLoRA adapters (47.7 MB) on top of `google/medgemma-1.5-4b-it`

> ⚠️ **Clinical Disclaimer**: Diagnostic support tool only. Final clinical decisions are the responsibility of the treating physician.

**Apache 2.0 — Said Moreno, 2026 | MedGemma Competition**
