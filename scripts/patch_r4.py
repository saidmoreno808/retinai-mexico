"""Patch notebook para Ronda 4."""
import json, sys, os
sys.stdout.reconfigure(encoding='utf-8')

NB_PATH = os.path.join(os.path.dirname(__file__), '..', 'notebooks', 'kaggle',
                       '07_medgemma_qlora_checkpoint.ipynb')

with open(NB_PATH, 'r', encoding='utf-8') as f:
    nb = json.load(f)

cells_by_id = {cell.get('id', ''): cell for cell in nb['cells']}

def set_source(cid, src):
    if cid not in cells_by_id:
        print(f"ERROR: cell {cid} no encontrada")
        return
    lines = src.split('\n')
    cells_by_id[cid]['source'] = [line + '\n' for line in lines[:-1]] + ([lines[-1]] if lines[-1] else [])
    print(f"OK: cell {cid} ({len(lines)} lineas)")

# ══════════════════════════════════════════════════════════════════════════════
# CELL f1a2b3c4 — CFG Ronda 4
# ══════════════════════════════════════════════════════════════════════════════
set_source('f1a2b3c4', """\
# ─── Configuración Principal ─────────────────────────────────────────────────
# RONDA 4 activa — base: R2 (QWK=0.9017, 615 steps)
# R3 descartada: sampler sqrt(0.5) sobre-corrigió → grades 3/4 colapsaron a grade 2
# Estrategia R4:
#   * Sampler ultra-suave (power=0.25) + clinical_weights altos en grades 3/4
#   * Duplicación explícita de grades 3/4 en dataset ANTES del sampler
#   * Label smoothing 0.1 — evita sobreconfianza en clase mayoritaria
#   * Augmentación reducida (rot +-15) — R3 con +-30 afectó minorías
#   * LR=2e-5 (curriculum: R1=2e-4 -> R2=1e-4 -> R3=5e-5 -> R4=2e-5)
# Ref: Lin CVPR 2019 (class-balanced loss), EfficientNet APTOS gold QWK=0.930
CFG = {
    # Modelo
    "model_id": "google/medgemma-1.5-4b-it",
    "image_size": 448,

    # QLoRA (sin cambios)
    "lora_r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "lora_target_modules": ["q_proj", "v_proj", "k_proj", "o_proj"],

    # Training R4
    "learning_rate": 2e-5,
    "batch_size_per_device": 1,
    "gradient_accumulation_steps": 8,
    "warmup_steps": 5,
    "max_grad_norm": 0.3,    # muy conservador — evita saltos con LR bajo
    "save_steps": 50,
    "logging_steps": 10,

    # Datos
    "data_dir": "/kaggle/input/aptos2019-blindness-detection",
    "val_fraction": 0.1,
    "seed": 42,

    # Salida
    "output_dir": "/kaggle/working/checkpoints",
    "metadata_path": "/kaggle/working/training_metadata.json",

    # ── RONDA 4 ──────────────────────────────────────────────────────────────
    # Reanudamos desde R2: QWK R2=0.9017 > R3=0.866
    "resume_from_checkpoint": "808Tecnologia/retinai-medgemma-r2-checkpoint",
    "round": 4,
    "steps_completed_prev": 615,   # R1(272) + R2(343) = 3 epochs (R3 descartada)

    # 8 epochs totales = 5 adicionales sobre los 3 de R1+R2
    "target_epochs": 8,

    # ── HuggingFace Push ──────────────────────────────────────────────────────
    "hf_push_repo": "808Tecnologia/retinai-medgemma-r4-checkpoint",
    "push_every_steps": 100,

    # ── Augmentación R4 (reducida vs R3) ─────────────────────────────────────
    # R3: rot +-30, color +-0.2 → grades 3/4 distorsionados por augmentación agresiva
    # R4: rot +-15, color +-0.1 → útil sin dañar representación de minorías
    "augment_train": True,
    "augment_prob_flip": 0.5,
    "augment_prob_vflip": 0.2,
    "augment_max_rotation": 15,
    "augment_color_range": 0.1,

    # ── Sampler ultra-suave R4 ────────────────────────────────────────────────
    # R2: (1/freq)^1.0  → grade 3 sobre-pred (27 vs 11)
    # R3: (1/freq)^0.5  → grade 3 bajo-pred  (3  vs 11)  oscilación
    # R4: (1/freq)^0.25 → casi-uniforme, sin oscilación
    "sampler_power": 0.25,
    "clinical_weights": {0: 1.0, 1: 1.8, 2: 1.0, 3: 4.0, 4: 6.0},
    # Grade 1: +1.8x (R3 bajo-predijo 15 vs 21)
    # Grade 2: =1.0x (R3 sobre-predijo 78 vs 51, sin boost)
    # Grade 3: +4.0x (critico clinico, R3 lo ignoro 3 vs 11)
    # Grade 4: +6.0x (solo ~25 imgs, sin boost severo el modelo lo ignora)

    # ── Dataset duplication (nuevo R4) ───────────────────────────────────────
    # Grades 3 y 4 tan escasos que el sampler solo no compensa
    # Duplicamos fisicamente antes del sampler
    "duplicate_grade3": 2,   # grade 3: 2x extra -> total 3x
    "duplicate_grade4": 3,   # grade 4: 3x extra -> total 4x

    # ── Label Smoothing (nuevo R4) ────────────────────────────────────────────
    # Evita sobreconfianza en grades 0/2 (mayorias)
    # Estandar para clasificacion medica desbalanceada
    "label_smoothing": 0.1,

    # ── Early Stopping ────────────────────────────────────────────────────────
    "early_stopping_patience": 5,   # R3: 3 → R4: 5 (LR bajo necesita mas tiempo)
    "eval_steps": 100,
}

os.makedirs(CFG["output_dir"], exist_ok=True)

IS_ROUND2 = False
IS_ROUND3 = False
IS_ROUND4 = True

print(f"Ronda: {CFG['round']} | Resume: {CFG['resume_from_checkpoint']}")
print(f"\\nR4 activada:")
print(f"  Checkpoint base:     {CFG['resume_from_checkpoint']}  (R3 descartada)")
print(f"  Steps previos:       {CFG['steps_completed_prev']} (R1+R2 = 3 epochs)")
print(f"  Epochs objetivo:     {CFG['target_epochs']} (5 adicionales)")
print(f"  LR:                  {CFG['learning_rate']}  (R1:2e-4->R2:1e-4->R3:5e-5->R4:2e-5)")
print(f"  max_grad_norm:       {CFG['max_grad_norm']}")
print(f"  Sampler power:       {CFG['sampler_power']} (ultra-suave vs R3=0.5)")
print(f"  Dataset dup:         grade3 x{CFG['duplicate_grade3']+1}, grade4 x{CFG['duplicate_grade4']+1}")
print(f"  Label smoothing:     {CFG['label_smoothing']}")
print(f"  Augmentacion:        flip+rot+-{CFG['augment_max_rotation']}+color+-{int(CFG['augment_color_range']*100)}%")
print(f"  Early stopping:      paciencia={CFG['early_stopping_patience']} evals")
print(f"  HF Push cada:        {CFG['push_every_steps']} steps -> {CFG['hf_push_repo']}")
print(f"\\nObjetivo R4: QWK>0.93, Accuracy>85%, grade3 recall>70%, grade4 recall>65%")
""")

# ══════════════════════════════════════════════════════════════════════════════
# CELL a4b5c6d7 — Dataset + Sampler con duplicación de grades 3/4
# ══════════════════════════════════════════════════════════════════════════════
set_source('a4b5c6d7', """\
from torch.utils.data import WeightedRandomSampler

img_dir = f"{CFG['data_dir']}/train_images"

# ── NUEVA R4: Duplicación explícita de grades 3 y 4 ─────────────────────────
# Problema R3: grades 3 (~177 imgs) y 4 (~25 imgs) tan escasos que el
# sampler no logra compensar la diferencia vs grade 0 (~1805 imgs).
# Solución: duplicar fisicamente en train_df ANTES del sampler.
#   grade 3: 2x extra → de ~177 a ~531 imgs
#   grade 4: 3x extra → de ~25  a ~100 imgs
# Efecto: modelo ve grades 3/4 con mucha más frecuencia en cada epoch.

train_df_aug = train_df.copy()
grade3_rows  = train_df[train_df["diagnosis"] == 3]
grade4_rows  = train_df[train_df["diagnosis"] == 4]

n_extra_3 = CFG.get("duplicate_grade3", 2)
n_extra_4 = CFG.get("duplicate_grade4", 3)

if n_extra_3 > 0:
    train_df_aug = pd.concat(
        [train_df_aug] + [grade3_rows] * n_extra_3, ignore_index=True
    )
if n_extra_4 > 0:
    train_df_aug = pd.concat(
        [train_df_aug] + [grade4_rows] * n_extra_4, ignore_index=True
    )

# Shuffle para mezclar duplicados con originales
train_df_aug = train_df_aug.sample(frac=1, random_state=CFG["seed"]).reset_index(drop=True)

counts_before = train_df["diagnosis"].value_counts().sort_index()
counts_after  = train_df_aug["diagnosis"].value_counts().sort_index()
print("Dataset duplication R4:")
for g in range(5):
    b   = int(counts_before.get(g, 0))
    a   = int(counts_after.get(g, 0))
    bar = "#" * min(a // 20, 60)
    mult = f"{a/b:.1f}x" if b > 0 else "?"
    print(f"  Grade {g}: {b:4d} -> {a:4d}  ({mult})  {bar}")

# augment=True en train, False en val
train_dataset = APTOSDataset(train_df_aug, processor, img_dir, max_length=768, augment=CFG["augment_train"])
val_dataset   = APTOSDataset(val_df,       processor, img_dir, max_length=768, augment=False)

# ─── Calcular steps ───────────────────────────────────────────────────────────
# NOTA: STEPS_PER_EPOCH usa train_df_aug (aumentado por duplicacion)
STEPS_PER_EPOCH     = len(train_dataset) // (
    CFG["batch_size_per_device"] * 2 * CFG["gradient_accumulation_steps"]
)
TOTAL_STEPS_3EPOCHS = STEPS_PER_EPOCH * 3
TARGET_TOTAL_STEPS  = STEPS_PER_EPOCH * CFG["target_epochs"]
STEPS_DONE_TOTAL    = CFG["steps_completed_prev"]   # 615 (R1+R2)
MAX_STEPS           = max(TARGET_TOTAL_STEPS - STEPS_DONE_TOTAL, 1)
WARMUP_STEPS        = CFG["warmup_steps"]
STEPS_TODAY_ESTIMATE = MAX_STEPS

print(f"\\nSteps por epoch (con dup): {STEPS_PER_EPOCH}")
print(f"Target ({CFG['target_epochs']} epochs total):  {TARGET_TOTAL_STEPS}")
print(f"Steps completados (R1+R2): {STEPS_DONE_TOTAL}")
print(f"Steps a entrenar en R4:    {MAX_STEPS}  (~{MAX_STEPS/STEPS_PER_EPOCH:.2f} epochs adicionales)")

# ── Verificar label masking ───────────────────────────────────────────────────
sample  = train_dataset[0]
_pad_id = processor.tokenizer.pad_token_id or 0
n_real  = (sample["labels"] != -100).sum().item()
print(f"Tokens con loss (esperado 1):  {n_real}  {'OK' if n_real == 1 else 'ADVERTENCIA'}")

# ── WeightedRandomSampler ULTRA-SUAVE R4 ──────────────────────────────────────
# R2: (1/freq)^1.0  -> grade 3 sobre-pred (27 vs 11)
# R3: (1/freq)^0.5  -> grade 3 bajo-pred  (3  vs 11)  oscilacion severa
# R4: (1/freq)^0.25 -> casi-uniforme sin oscilacion, + clinical_weights altos
class_counts      = train_df_aug["diagnosis"].value_counts().sort_index()
clinical_w        = CFG["clinical_weights"]
p                 = CFG["sampler_power"]   # 0.25

sample_weight_map = {
    g: (1.0 / float(class_counts[g])) ** p * clinical_w[g]
    for g in range(5)
}
base = sample_weight_map[0]
sample_weight_map = {g: w / base for g, w in sample_weight_map.items()}

sample_weights = torch.tensor(
    train_df_aug["diagnosis"].map(sample_weight_map).values, dtype=torch.float32
)
train_sampler = WeightedRandomSampler(
    weights=sample_weights,
    num_samples=len(sample_weights),
    replacement=True,
)

print(f"\\nWeightedRandomSampler R4 (power={p} + clinical + dup):")
for g in range(5):
    cnt_orig = int(counts_before.get(g, 0))
    cnt_aug  = int(class_counts.get(g, 0))
    w        = sample_weight_map[g]
    r2_w     = (1.0 / float(counts_before[g])) / (1.0 / float(counts_before[0]))
    print(f"  Grade {g}: {cnt_orig}->{cnt_aug} imgs | sampler={w:.2f}x  (R2 equiv={r2_w:.1f}x)")
""")

# ══════════════════════════════════════════════════════════════════════════════
# CELL e4f5a6b7 — TrainingArguments con label_smoothing_factor
# ══════════════════════════════════════════════════════════════════════════════
set_source('e4f5a6b7', """\
from transformers import EarlyStoppingCallback

training_args = TrainingArguments(
    output_dir=CFG["output_dir"],
    max_steps=MAX_STEPS,

    # Batch
    per_device_train_batch_size=CFG["batch_size_per_device"],
    gradient_accumulation_steps=CFG["gradient_accumulation_steps"],
    per_device_eval_batch_size=2,

    # Optimizer
    learning_rate=CFG["learning_rate"],
    warmup_steps=WARMUP_STEPS,
    lr_scheduler_type="cosine",
    optim="paged_adamw_8bit",
    max_grad_norm=CFG["max_grad_norm"],
    weight_decay=0.01,

    # Precision
    fp16=True,
    bf16=False,
    gradient_checkpointing=True,

    # Label Smoothing R4
    # Reduce sobreconfianza en grades 0/2 (mayorias).
    # 0.1 redistribuye 10% de prob a clases alternativas -> grades 3/4 reciben mas señal.
    label_smoothing_factor=CFG["label_smoothing"],

    # Checkpointing + Early Stopping
    # REGLA: save_steps == eval_steps para load_best_model_at_end=True
    eval_strategy="steps",
    eval_steps=100,
    save_strategy="steps",
    save_steps=100,
    save_total_limit=4,
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False,

    # Logging
    logging_steps=CFG["logging_steps"],
    report_to="none",

    # Misc
    seed=CFG["seed"],
    dataloader_num_workers=2,
    remove_unused_columns=False,
    dataloader_pin_memory=True,
)

early_stopping = EarlyStoppingCallback(
    early_stopping_patience=CFG["early_stopping_patience"],
    early_stopping_threshold=0.001,
)

print("TrainingArguments R4 configurados:")
print(f"  max_steps:           {MAX_STEPS}  ({MAX_STEPS/STEPS_PER_EPOCH:.2f} epochs adicionales)")
print(f"  label_smoothing:     {CFG['label_smoothing']}  (nuevo R4 — reduce sobreconfianza)")
print(f"  eval_steps:          100")
print(f"  save_steps:          100  (= eval_steps)")
print(f"  early_stopping:      paciencia={CFG['early_stopping_patience']} evals (~2.5 epochs)")
print(f"  load_best_model:     True")
print(f"  learning_rate:       {CFG['learning_rate']}  (cosine sobre {MAX_STEPS} steps)")
print(f"  max_grad_norm:       {CFG['max_grad_norm']}  (muy conservador)")
""")

# ══════════════════════════════════════════════════════════════════════════════
# CELL e3f4a5b6 — Model loading comment
# ══════════════════════════════════════════════════════════════════════════════
set_source('e3f4a5b6', """\
# Ronda 4: carga desde checkpoint R2 (R3 descartada — QWK 0.866 < R2 0.9017)
from peft import PeftModel
print(f"[{elapsed_str()}] Ronda {CFG['round']}: cargando adaptadores LoRA desde HF...")
print(f"  Repo: {CFG['resume_from_checkpoint']}")
model = PeftModel.from_pretrained(
    model,
    CFG["resume_from_checkpoint"],
    token=hf_token,
    is_trainable=True,   # CRITICO: sin esto los parametros quedan frozen
)
model.print_trainable_parameters()
print(f"[{elapsed_str()}] Adaptadores R2 cargados — listo para Ronda 4")

for i in range(torch.cuda.device_count()):
    allocated = torch.cuda.memory_allocated(i) / 1e9
    reserved  = torch.cuda.memory_reserved(i) / 1e9
    print(f"GPU {i}: {allocated:.1f}GB allocated / {reserved:.1f}GB reserved")
""")

# Guardar
with open(NB_PATH, 'w', encoding='utf-8') as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)

print("\nNotebook guardado correctamente.")
