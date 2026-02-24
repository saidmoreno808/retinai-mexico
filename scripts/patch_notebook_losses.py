"""
Script para parchear el notebook Kaggle con Focal Loss + Ordinal Regression.
Ejecutar: python scripts/patch_notebook_losses.py
"""
import json
import sys

NOTEBOOK_PATH = "notebooks/kaggle/07_medgemma_qlora_checkpoint.ipynb"

# ── Celda nueva: GRADE_TOKEN_IDS + funciones de pérdida ─────────────────────
NEW_LOSS_CELL_SOURCE = '''\
## Perdida Compuesta: Focal Loss + Regresion Ordinal
# Ref: Focal Loss gamma=2 optimo APTOS (Springer Nature 2025)
#      Dual-task regression para ordinalidad ICDR (MAFNet, Nature 2025)
#
# total_loss = FocalLoss(gamma=2) + lambda_reg * OrdinalHuberLoss
# FocalLoss: Pone ~4x mas peso en grados dificiles (3-4) vs faciles (0)
# OrdinalLoss: Penaliza errores lejanos (0->4 >> 1->2), aprende ordinalidad ICDR

import torch.nn.functional as _F

# Token IDs para "0","1","2","3","4" en el tokenizador de MedGemma
# Necesario para extraer logits de los 5 grados ICDR del output del LLM
GRADE_TOKEN_IDS = [
    processor.tokenizer.encode(str(i), add_special_tokens=False)[0]
    for i in range(5)
]
GRADE_VALUES = torch.tensor([0.0, 1.0, 2.0, 3.0, 4.0])

print("GRADE_TOKEN_IDS (token IDs de '0' a '4'):", GRADE_TOKEN_IDS)
print("Verificacion:")
for _i, _tid in enumerate(GRADE_TOKEN_IDS):
    _decoded = processor.tokenizer.decode([_tid])
    print(f"  Grado {_i} -> token_id={_tid} -> decode='{_decoded}'")


def _focal_loss(logits, labels, gamma=2.0, alpha=1.0):
    """Focal Loss sobre posiciones activas del LLM.
    logits: (N, vocab_size), labels: (N,) sin -100.
    """
    ce = _F.cross_entropy(logits, labels, reduction="none")  # (N,)
    pt = torch.exp(-ce)
    return (alpha * (1 - pt) ** gamma * ce).mean()


def _ordinal_loss(logits, labels, grade_token_ids, grade_values, delta=1.0):
    """Regresion ordinal: penaliza errores lejanos al grado verdadero.
    logits: (N, vocab_size), labels: (N,) token IDs del grado correcto.
    """
    device = logits.device
    grade_ids = torch.tensor(grade_token_ids, device=device)
    grade_vals = grade_values.to(device)

    grade_logits = logits[:, grade_ids]               # (N, 5)
    grade_probs  = _F.softmax(grade_logits, dim=-1)   # (N, 5)
    expected     = (grade_probs * grade_vals).sum(-1)  # (N,)

    true_grade = torch.zeros(labels.shape[0], device=device)
    valid_mask = torch.zeros(labels.shape[0], device=device, dtype=torch.bool)
    for _idx, _tid in enumerate(grade_ids):
        _hit = (labels == _tid)
        true_grade[_hit] = float(_idx)
        valid_mask |= _hit

    if valid_mask.sum() == 0:
        return torch.tensor(0.0, device=device, requires_grad=True)

    return _F.huber_loss(expected[valid_mask], true_grade[valid_mask], delta=delta)


# Hiperparametros de la perdida compuesta
FOCAL_GAMMA = 2.0   # Optimo APTOS (Springer 2025)
FOCAL_ALPHA = 1.0   # Sin doble-correccion (ya usamos WeightedRandomSampler)
LAMBDA_REG  = 0.3   # Peso de regresion ordinal (regularizador, no dominante)
HUBER_DELTA = 1.0   # Penalizacion lineal para errores > 1 grado ICDR

print(f"\\nCompositeLoss configurado:")
print(f"  FocalLoss(gamma={FOCAL_GAMMA}, alpha={FOCAL_ALPHA})")
print(f"  OrdinalLoss(huber_delta={HUBER_DELTA}) x lambda={LAMBDA_REG}")
print(f"  Formula: total = focal + {LAMBDA_REG} * ordinal")
'''

# ── WeightedTrainer v2 con compute_loss ─────────────────────────────────────
NEW_TRAINER_SOURCE = '''\
class WeightedTrainer(Trainer):
    """Trainer con WeightedRandomSampler + perdida compuesta (Focal + Ordinal).

    Mejoras vs Ronda 1:
    - WeightedRandomSampler: balancea frecuencia de muestras por clase
    - FocalLoss(gamma=2): pone mas peso en grados 3-4 dificiles de predecir
    - OrdinalRegressionLoss: penaliza errores lejanos, aprende ordinalidad ICDR

    total_loss = FocalLoss + lambda_reg * OrdinalLoss
    """

    def __init__(self, *args, train_sampler=None, **kwargs):
        super().__init__(*args, **kwargs)
        self._weighted_sampler = train_sampler

    def _get_train_sampler(self):
        if self._weighted_sampler is not None:
            return self._weighted_sampler
        return super()._get_train_sampler()

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels  = inputs.get("labels")
        outputs = model(**inputs)
        logits  = outputs.logits   # (B, seq_len, vocab_size)

        # Causal LM shift: logits[t] predice labels[t+1]
        shift_logits = logits[:, :-1, :].contiguous()   # (B, S-1, V)
        shift_labels = labels[:, 1:].contiguous()        # (B, S-1)

        flat_logits = shift_logits.view(-1, shift_logits.size(-1))
        flat_labels = shift_labels.view(-1)

        active = flat_labels != -100
        if active.sum() == 0:
            # Fallback: usar loss del modelo si no hay tokens activos
            loss = outputs.loss if outputs.loss is not None else torch.tensor(
                0.0, device=logits.device, requires_grad=True
            )
            return (loss, outputs) if return_outputs else loss

        act_logits = flat_logits[active]   # (N, V)
        act_labels = flat_labels[active]   # (N,)

        # 1. Focal Loss
        focal = _focal_loss(act_logits, act_labels, gamma=FOCAL_GAMMA, alpha=FOCAL_ALPHA)

        # 2. Ordinal Regression Loss
        ordinal = _ordinal_loss(
            act_logits, act_labels,
            grade_token_ids=GRADE_TOKEN_IDS,
            grade_values=GRADE_VALUES,
            delta=HUBER_DELTA,
        )

        # 3. Loss compuesto
        total_loss = focal + LAMBDA_REG * ordinal

        return (total_loss, outputs) if return_outputs else total_loss


print("WeightedTrainer v2 definido (Focal Loss + Ordinal Regression)")
print(f"  WeightedRandomSampler : activo (fix desbalance clases)")
print(f"  FocalLoss gamma       : {FOCAL_GAMMA}  (optimo APTOS, Springer 2025)")
print(f"  OrdinalLoss lambda    : {LAMBDA_REG}  (MAFNet, Nature 2025)")
print(f"  Loss formula          : focal + {LAMBDA_REG} * ordinal")
print(f"  Impacto esperado      : grado 3 severa > 0 pred, QWK +0.03-0.05")
'''

# ── Trainer instantiation actualizado ────────────────────────────────────────
NEW_TRAIN_INSTANTIATION = '''\
trainer = WeightedTrainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    callbacks=[budget_callback],
    train_sampler=train_sampler,     # WeightedRandomSampler (fix grado 3 severa)
)

round_label = f"RONDA {CFG['round']}"
print(f"[{elapsed_str()}] INICIANDO ENTRENAMIENTO -- {round_label}")
print(f"  Steps objetivo:   {MAX_STEPS}  ({'restantes' if IS_ROUND2 else '3 epochs completos'})")
print(f"  Epochs estimados: {MAX_STEPS / STEPS_PER_EPOCH:.2f}")
print(f"  Budget restante:  {time_remaining() / 3600:.2f}h")
print(f"  Sampler:          WeightedRandomSampler activo")
print(f"  Loss:             Focal(gamma={FOCAL_GAMMA}) + {LAMBDA_REG}*Ordinal(delta={HUBER_DELTA})")
if IS_ROUND2:
    print(f"  Pesos cargados:   {CFG['resume_from_checkpoint']} (via PeftModel.from_pretrained)")
    print(f"  Optimizer:        FRESCO con LR={CFG['learning_rate']} (coseno sobre {MAX_STEPS} steps)")
print("-" * 60)

# NOTA: resume_from_checkpoint=None siempre aqui.
# Los pesos LoRA ya estan cargados arriba con PeftModel.from_pretrained.
# El Trainer de HuggingFace NO soporta URLs de HuggingFace Hub en este parametro.
train_result = trainer.train(resume_from_checkpoint=None)
'''


def main():
    with open(NOTEBOOK_PATH, encoding="utf-8") as f:
        nb = json.load(f)

    cells = nb["cells"]

    # Verificar posiciones actuales
    cell_ids = [c.get("id", "") for c in cells]
    idx_sampler = next(i for i, c in enumerate(cells) if c.get("id") == "a4b5c6d7")
    idx_trainer = next(i for i, c in enumerate(cells) if c.get("id") == "fs66eglanwa")
    idx_train   = next(i for i, c in enumerate(cells) if c.get("id") == "a5b6c7d8")

    print(f"Celda WeightedRandomSampler : idx={idx_sampler}")
    print(f"Celda WeightedTrainer       : idx={idx_trainer}")
    print(f"Celda trainer.train()       : idx={idx_train}")

    # 1. Insertar celda de pérdida DESPUÉS de WeightedRandomSampler
    new_cell = {
        "cell_type": "code",
        "id": "loss_composite_cell",
        "metadata": {},
        "source": NEW_LOSS_CELL_SOURCE,
        "outputs": [],
        "execution_count": None,
    }
    cells.insert(idx_sampler + 1, new_cell)

    # Recalcular índices tras inserción
    idx_trainer = next(i for i, c in enumerate(cells) if c.get("id") == "fs66eglanwa")
    idx_train   = next(i for i, c in enumerate(cells) if c.get("id") == "a5b6c7d8")

    # 2. Reemplazar WeightedTrainer con v2
    cells[idx_trainer]["source"] = NEW_TRAINER_SOURCE

    # 3. Actualizar trainer instantiation
    cells[idx_train]["source"] = NEW_TRAIN_INSTANTIATION

    with open(NOTEBOOK_PATH, "w", encoding="utf-8") as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)

    print(f"\nNotebook actualizado exitosamente:")
    print(f"  [nuevo] loss_composite_cell en idx={idx_sampler + 1}")
    print(f"  [mod]   WeightedTrainer v2 en idx={idx_trainer}")
    print(f"  [mod]   trainer.train() en idx={idx_train}")
    print(f"  Total celdas: {len(cells)}")


if __name__ == "__main__":
    main()
