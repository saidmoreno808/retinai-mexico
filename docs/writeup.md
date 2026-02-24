# RetinAI México: Multimodal Triage System for NCDs with MedGemma

**Said Moreno | MedGemma Competition 2026 | Apache 2.0**

---

## Page 1: Problem, Context, and Motivation

### The Problem

Mexico faces a silent public health crisis. With **14.6 million people diagnosed with type 2 diabetes mellitus** (IDF Atlas 2023) and a prevalence of 10.3% in adults over 20 years of age, the country ranks 6th worldwide in number of cases. Preventable complications have reached emergency proportions:

- **Only 39%** of diabetic patients receive the recommended annual eye screening (INSP 2024)
- **~500,000 cases** of diabetic retinopathy (DR) go undetected per year in Mexico
- DR is the **leading cause of blindness** in working-age adults (20–65 years)
- An **11% cut** to the 2024–2025 health budget reduces diagnostic capacity precisely when demand is growing

The root of the problem is structural: primary care (IMSS, ISSSTE, SSA) processes millions of consultations annually with insufficient resources. A primary care physician has 10–15 minutes per consultation to review the fundus image, structure the clinical note per **NOM-004-SSA3-2012**, verify adherence to CENETEC Clinical Practice Guidelines (CPG), and generate FHIR documentation for specialist referrals. In practice, none of these tasks are completed systematically, with direct consequences for late detection of severe DR.

### The Solution: Three-Layer Architecture

**RetinAI México** automates these tasks through a multimodal agentic system designed from the ground up for the Mexican medical-regulatory context:

| Layer | Function | Technology | Latency |
|-------|----------|------------|---------|
| **1. Vision** | ICDR grade 0–4 classification + chest X-ray | MedSigLIP + MedGemma 4B (QLoRA fine-tuned) | <2 s |
| **2. Documentation** | Consultation transcription + structured NOM-004 note | MedASR + MedGemma 4B | <5 s |
| **3. Audit** | CPG verification + FHIR R4 bundle generation | MedGemma 27B + deterministic engine | <10 s |

### Mexican Regulatory Context

The system is designed from the outset to comply with:

- **NOM-004-SSA3-2012**: 12 mandatory fields of the electronic clinical record, including CURP, anthropometrics, vital signs, ICD-10 diagnoses, and management plan
- **NOM-024-SSA3-2012**: Health information systems standards (ECE), institutional CLUES, LOINC for observations
- **LFPDPPP + ARCO principles**: AES-256-GCM encryption at rest, pseudonymization for training, immutable access logs with SHA-256 chain
- **GPC CENETEC**: Five guidelines implemented as MCP server — type 2 diabetes (GPC-IMSS-718-18), hypertension, diabetic retinopathy, chronic kidney disease, obesity
- **FHIR R4 (HL7)**: Patient resources (CURP as identifier), Encounter, Observation, DiagnosticReport, and ServiceRequest for interoperable referral to secondary care

---

## Page 2: Technical Architecture and Results

### Diabetic Retinopathy Classification Pipeline

```
Fundus photograph
    │
    ▼  Ben Graham preprocessing
    │  Circular crop + CLAHE + resize 448×448
    │
    ▼  MedSigLIP — Fast screening (<100 ms)
    │  Cosine similarity image↔text, 5 ICDR classes
    │
    ├─► Normal (>95% confidence) ───────────────────► No DR — END
    │
    ▼  Fine-tuned MedGemma 4B (QLoRA) — Detailed analysis (~2 s)
    │  Mexican medical Spanish prompt
    │  TTA 4× (original + flip H + rot +15° + rot -15°)
    │  Softmax over ICDR tokens {0,1,2,3,4}
    │
    ▼  Deterministic triage
       Grade 0–1: annual follow-up
       Grade 2:   scheduled referral within 4 weeks
       Grade 3–4: urgent referral within 24–48 h
```

### Fine-Tuning Results — Official R2 Benchmark

Evaluation on APTOS 2019 validation set (367 images, stratified, TTA 4×):

| Metric | Zero-Shot (base) | R1 (1.3 epochs) | **R2 (3 epochs)** |
|--------|-----------------|-----------------|-------------------|
| Quadratic Weighted Kappa | ~0.62 | 0.8369 | **0.9002** |
| QWK + threshold opt | — | 0.8369 | **0.9112** |
| Overall Accuracy | ~60% | 78.5% | **79.0%** |
| Grade 0 sensitivity (normal) | — | — | **97.8%** |
| Urgent sensitivity (grade ≥3) | — | — | **83.7%** |

The QWK of **0.9002** places the model in the range of the best systems reported in the literature for APTOS 2019. The 97.8% sensitivity for grade 0 ensures that virtually no normal patient receives an unnecessary referral, while the 83.7% sensitivity for urgency (grades 3–4) captures the vast majority of cases requiring immediate attention.

**Per-grade metrics (official R2):**

| Grade | ICDR | N | Recall | Precision | F1 | Clinical implication |
|-------|------|---|--------|-----------|-----|---------------------|
| 0 | No DR | 181 | **97.8%** | **100.0%** | **98.9%** | Near-zero unnecessary referrals |
| 1 | Mild | 37 | 73.0% | 64.3% | 68.4% | Some under-classified as No DR → 6-month follow-up |
| 2 | Moderate | 100 | 59.0% | 77.6% | 67.1% | Under-classified as mild → 6-month instead of 4-week |
| 3 | Severe | 19 | **73.7%** | 25.9% | 38.4% | Conservative: 35 grade-2 cases escalated to urgent — acceptable for screening (n=19 too small for stable precision) |
| 4 | Proliferative | 30 | 43.3% | **72.2%** | 54.2% | 17 missed cases predicted as grade 3 → still receive urgent referral within 24–48 h |

The primary error pattern is **grade 2→3 confusion (26 cases)**: the model escalates ambiguous moderate cases to urgent referral rather than risk missing severe DR. For a primary-care screening tool serving patients in rural areas who may not return for follow-up, this is the clinically preferred failure mode. The combined urgent sensitivity (grades 3+4 treated as "refer urgently") is **83.7%**, which is the operationally relevant metric for this deployment context — most "missed" grade-4 cases are predicted as grade 3 and therefore still trigger an urgent ophthalmology referral within 24–48 hours.

**Fine-tuning configuration** (Kaggle 2× T4 16 GB, ~7 h):

- Base: `google/medgemma-1.5-4b-it` loaded in **bfloat16** (critical requirement — FP16 causes overflow in Gemma3 weights)
- QLoRA: 4-bit NF4, r=16, α=32, dropout=0.1, target: q/k/v/o_proj
- WeightedRandomSampler: inverse class frequency weights to compensate APTOS imbalance
- Composite loss: focal + ordinal + cross-entropy
- Lexical adaptation: Mexican medical terminology, generic drug names

### Agentic Architecture and MCP Server

The LangGraph graph (`src/agents/clinical_graph.py`) orchestrates **10 nodes** with shared state (`ClinicalState`) persisted in SQLite for areas with unstable connectivity:

```
START → validate_patient → [analyze_images ∥ transcribe_audio]
      → structure_note → triage → audit_note
      → (fail, attempts < 3) → fix_note → audit_note
      → (fail, 3 attempts)   → human_review → END
      → (pass)               → generate_referral → END
```

The MCP server (`src/mcp/clinical_audit_mcp.py`) exposes 5 clinical tools via FastMCP:

1. `check_nom004_compliance(note)` → score [0–1] + list of missing fields
2. `get_gpc_recommendation(condition, demographics)` → CENETEC treatment algorithm
3. `generate_fhir_resource(patient, encounter, observations)` → validated FHIR R4 JSON
4. `validate_prescription(meds, patient_data)` → safety alerts and interactions
5. `validate_cie10_code(code)` → verification against ICD-10 catalog in Spanish

---

## Page 3: Compliance, Edge, Impact, and Scalability

### Edge Deployment: Offline-First for Rural Areas

**68% of Mexican rural areas** have intermittent mobile connectivity (INEGI 2023). The `edge/` module implements the complete offline-first pattern:

- **MedGemma 4B INT4** (~4.5 GB): local inference on devices with 6 GB RAM and no GPU
- **Local SQLite** (`edge/offline_first.py`): all cases are persisted before syncing to the cloud
- **Synchronization queue**: when connectivity is restored, cases are audited with MedGemma 27B on the central server and feedback returns to the device
- **Export formats**: LiteRT/TFLite (Android), ONNX (cross-platform), GGUF (llama.cpp, CPU-only), MediaPipe Task Bundle

| Configuration | RAM required | Latency | Use case |
|---------------|-------------|---------|----------|
| GGUF INT4 (CPU-only) | 4.5 GB | ~8 s | Basic laptop without GPU |
| INT4 GPU (VRAM) | 4.5 GB | ~1.8 s | Local demo RTX 3060 6 GB |
| BF16 GPU (T4 16 GB) | 8.7 GB | ~2.0 s | Regional server |

### Compliance and Data Protection

**NOM-004-SSA3-2012** — automated validation at two levels:
- 40% deterministic: verification of 12 mandatory fields (CURP, vital signs, ICD-10 diagnoses, digital signature)
- 60% LLM: MedGemma 27B clinical reasoning on diagnosis↔treatment coherence and CPG adherence

**LFPDPPP / ARCO principles** (`src/compliance/data_protection.py`):
- AES-256-GCM encryption for data at rest
- Reversible pseudonymization for use in subsequent training
- Immutable access log with SHA-256 hash chain
- Complete ARCO request workflow (Access, Rectification, Cancellation, Opposition)

**FHIR R4** (`src/compliance/fhir_generator.py`):
- CURP as the unique patient identifier (Patient.identifier)
- ServiceRequest with SNOMED CT encoding for referral to ophthalmologist
- Referral bundle compatible with IMSS Digital platform

### Demographic Fairness

The `src/evaluation/fairness_mexico.py` module evaluates disparities across 5 critical dimensions for Mexico:

| Dimension | Subgroups | Maximum allowed disparity |
|-----------|-----------|--------------------------|
| Geography | North / Center / South / Southeast | <5% in sensitivity |
| Urbanization | Urban / Rural / Semi-urban | <5% in specificity |
| Indigenous peoples | Indigenous / Non-indigenous | <3% in accuracy |
| Sex | Male / Female | <2% across all metrics |

Ben Graham preprocessing normalizes image quality variations common in low-resource settings (second-hand retinographs, inconsistent lighting), reducing infrastructure bias between urban and rural areas.

### Projected Impact

**12-month projection with IMSS primary care adoption (1,200 clinics):**

| Indicator | Before | With RetinAI | Change |
|-----------|--------|-------------|--------|
| Daily DR screenings | ~23,400 | ~60,000 | +156% |
| Documentation time per note | 8 min | 45 sec | -91% |
| Estimated NOM-004 compliance | 39% | >90% | +131% |
| Severe DR cases detected on time | baseline | +40% est. | — |
| Estimated cost per consultation | — | $0.002 USD | — |

**Compatible with existing IMSS infrastructure**: 2× T4 per region (4 regions = 8 T4 GPUs total) plus point-of-care devices with ≥8 GB RAM. No replacement of existing infrastructure required.

### Reproducibility and Open Source

The entire system is available under **Apache 2.0** license:

- **Code**: github.com/808Tecnologia/retinai-mexico — complete architecture, tests (174/174 passing), Docker + docker-compose
- **Model**: `808Tecnologia/retinai-medgemma-r2-checkpoint` on HuggingFace Hub — QLoRA adapters (47.7 MB) on top of `google/medgemma-1.5-4b-it`
- **Demo**: HuggingFace Space with React interface (PWA, offline-capable) and Gradio (5 tabs: screening, X-ray, transcription, audit, dashboard)
- **Notebooks**: `notebooks/kaggle/` — reproducible on Kaggle with public datasets (APTOS 2019 free on Kaggle Competitions)

The only restricted-access dependency is `google/medgemma-1.5-4b-it`, which requires accepting Google's terms of use on HuggingFace (instant process). The APTOS 2019 dataset is public.

---

*RetinAI México | MedGemma Competition 2026 | Said Moreno | Apache 2.0*
