"""
Métricas clínicas para evaluación del sistema RetinAI México v2.

Métricas implementadas:
  - Quadratic Weighted Kappa (QWK)       — métrica principal APTOS/ICDR
  - Sensibilidad por clase (recall)       — crítico para grados 3-4 (severa/proliferativa)
  - Especificidad por clase
  - AUC-ROC multiclase (One-vs-Rest)
  - F1 por clase
  - Matriz de confusión con análisis de errores adyacentes
  - Métricas de latencia (si se proveen tiempos)
  - Reporte de texto completo
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np


# ─────────────────────────────────────────────
# CONSTANTES
# ─────────────────────────────────────────────

GRADE_NAMES: Dict[int, str] = {
    0: "Sin RD",
    1: "Leve",
    2: "Moderada",
    3: "Severa",
    4: "Proliferativa",
}

N_CLASSES = 5  # ICDR grades 0-4


# ─────────────────────────────────────────────
# DATACLASSES DE RESULTADO
# ─────────────────────────────────────────────

@dataclass
class PerClassMetrics:
    """Métricas desagregadas por clase ICDR."""

    grade: int
    name: str
    support: int             # Número de muestras reales de esta clase
    sensitivity: float       # TP / (TP + FN) — recall
    specificity: float       # TN / (TN + FP)
    precision: float         # TP / (TP + FP)
    f1: float
    auc_roc: Optional[float] = None  # Requiere probabilidades


@dataclass
class ClinicalEvaluationResult:
    """Resultado completo de evaluación clínica."""

    # Métricas globales
    qwk: float                           # Quadratic Weighted Kappa
    accuracy: float
    macro_f1: float
    weighted_f1: float
    n_samples: int

    # Por clase
    per_class: List[PerClassMetrics] = field(default_factory=list)

    # AUC-ROC global (macro) si hay probabilidades
    auc_roc_macro: Optional[float] = None

    # Matriz de confusión (n_classes x n_classes)
    confusion_matrix: Optional[np.ndarray] = None

    # Porcentaje de errores adyacentes (grado predicho está a 1 de diferencia)
    adjacent_error_rate: Optional[float] = None

    # Métricas de latencia (opcionales)
    mean_latency_ms: Optional[float] = None
    p95_latency_ms: Optional[float] = None

    @property
    def clinically_relevant_sensitivity(self) -> float:
        """Sensibilidad promedio en grados 3-4 (severa/proliferativa).

        El sistema debe detectar estos grados con alta sensibilidad para
        evitar falsos negativos en casos que requieren derivación urgente.
        """
        sens = [
            pc.sensitivity
            for pc in self.per_class
            if pc.grade in (3, 4) and pc.support > 0
        ]
        return float(np.mean(sens)) if sens else 0.0

    @property
    def referral_sensitivity(self) -> float:
        """Sensibilidad para casos que requieren referencia (grados >= 2)."""
        sens = [
            pc.sensitivity
            for pc in self.per_class
            if pc.grade >= 2 and pc.support > 0
        ]
        return float(np.mean(sens)) if sens else 0.0


# ─────────────────────────────────────────────
# CLASE PRINCIPAL
# ─────────────────────────────────────────────

class ClinicalMetrics:
    """Calcula métricas clínicas para el sistema de tamizaje de RD.

    Uso básico:
        metrics = ClinicalMetrics()
        result = metrics.compute_all(y_true, y_pred)
        print(metrics.format_report(result))

    Con probabilidades (para AUC-ROC):
        result = metrics.compute_all(y_true, y_pred, y_proba)

    Con latencias:
        result = metrics.compute_all(y_true, y_pred, latencies_ms=[120, 95, ...])
    """

    def quadratic_weighted_kappa(
        self,
        y_true: Sequence[int],
        y_pred: Sequence[int],
        n_classes: int = N_CLASSES,
    ) -> float:
        """Quadratic Weighted Kappa (QWK) — métrica principal APTOS.

        Penaliza desacuerdos en proporción al cuadrado de la distancia
        entre grados, lo que lo hace adecuado para escala ordinal ICDR.

        Args:
            y_true: Etiquetas verdaderas (0-4).
            y_pred: Predicciones del modelo (0-4).
            n_classes: Número de clases (default 5 para ICDR).

        Returns:
            QWK en rango [-1, 1]. 1.0 = acuerdo perfecto.
        """
        y_true_arr = np.array(y_true, dtype=int)
        y_pred_arr = np.array(y_pred, dtype=int)
        n = len(y_true_arr)
        if n == 0:
            return 0.0

        # Matriz de pesos cuadráticos
        w = np.zeros((n_classes, n_classes))
        for i in range(n_classes):
            for j in range(n_classes):
                w[i, j] = (i - j) ** 2 / (n_classes - 1) ** 2

        # Matriz de confusión observada (O)
        O = np.zeros((n_classes, n_classes), dtype=float)
        for t, p in zip(y_true_arr, y_pred_arr):
            if 0 <= t < n_classes and 0 <= p < n_classes:
                O[t, p] += 1

        # Distribuciones marginales para construir matriz esperada (E)
        hist_true = np.bincount(y_true_arr, minlength=n_classes).astype(float)
        hist_pred = np.bincount(y_pred_arr, minlength=n_classes).astype(float)
        E = np.outer(hist_true, hist_pred) / n

        numerator   = np.sum(w * O)
        denominator = np.sum(w * E)

        if denominator == 0:
            return 1.0
        return 1.0 - numerator / denominator

    def confusion_matrix(
        self,
        y_true: Sequence[int],
        y_pred: Sequence[int],
        n_classes: int = N_CLASSES,
    ) -> np.ndarray:
        """Matriz de confusión (n_classes x n_classes).

        Args:
            y_true: Etiquetas verdaderas.
            y_pred: Predicciones del modelo.
            n_classes: Número de clases.

        Returns:
            ndarray de shape (n_classes, n_classes). cm[i,j] = muestras de
            clase i predichas como j.
        """
        cm = np.zeros((n_classes, n_classes), dtype=int)
        for t, p in zip(y_true, y_pred):
            if 0 <= t < n_classes and 0 <= p < n_classes:
                cm[t, p] += 1
        return cm

    def per_class_metrics(
        self,
        y_true: Sequence[int],
        y_pred: Sequence[int],
        y_proba: Optional[np.ndarray] = None,
        n_classes: int = N_CLASSES,
    ) -> List[PerClassMetrics]:
        """Calcula sensibilidad, especificidad, precision y F1 por clase.

        Args:
            y_true: Etiquetas verdaderas (0-4).
            y_pred: Predicciones (0-4).
            y_proba: Probabilidades del modelo shape (n_samples, n_classes).
                     Si se provee, se calcula AUC-ROC por clase.
            n_classes: Número de clases.

        Returns:
            Lista de PerClassMetrics, una por clase.
        """
        y_true_arr = np.array(y_true, dtype=int)
        y_pred_arr = np.array(y_pred, dtype=int)

        results = []
        for g in range(n_classes):
            # Binarizar: clase g vs resto
            y_bin_true = (y_true_arr == g).astype(int)
            y_bin_pred = (y_pred_arr == g).astype(int)

            tp = int(np.sum((y_bin_true == 1) & (y_bin_pred == 1)))
            tn = int(np.sum((y_bin_true == 0) & (y_bin_pred == 0)))
            fp = int(np.sum((y_bin_true == 0) & (y_bin_pred == 1)))
            fn = int(np.sum((y_bin_true == 1) & (y_bin_pred == 0)))

            sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
            precision   = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            f1 = (
                2 * precision * sensitivity / (precision + sensitivity)
                if (precision + sensitivity) > 0
                else 0.0
            )

            auc = None
            if y_proba is not None and y_proba.shape[1] > g:
                auc = self._binary_auc_roc(y_bin_true, y_proba[:, g])

            results.append(
                PerClassMetrics(
                    grade=g,
                    name=GRADE_NAMES[g],
                    support=int(np.sum(y_bin_true)),
                    sensitivity=round(sensitivity, 4),
                    specificity=round(specificity, 4),
                    precision=round(precision, 4),
                    f1=round(f1, 4),
                    auc_roc=round(auc, 4) if auc is not None else None,
                )
            )
        return results

    def _binary_auc_roc(
        self, y_true_bin: np.ndarray, scores: np.ndarray
    ) -> float:
        """AUC-ROC binario usando el método de la integral del trapecio.

        No depende de scikit-learn para evitar importaciones pesadas.

        Args:
            y_true_bin: Etiquetas binarias (0/1).
            scores: Puntuaciones / probabilidades para la clase positiva.

        Returns:
            AUC-ROC en [0, 1].
        """
        if np.sum(y_true_bin) == 0 or np.sum(1 - y_true_bin) == 0:
            return 0.5  # Clase ausente — AUC indefinida, reportar 0.5

        sorted_idx = np.argsort(-scores)
        y_sorted   = y_true_bin[sorted_idx]

        n_pos = np.sum(y_true_bin)
        n_neg = len(y_true_bin) - n_pos

        tps = np.cumsum(y_sorted)
        fps = np.cumsum(1 - y_sorted)

        tpr = tps / n_pos
        fpr = fps / n_neg

        # Trapecio
        auc = float(np.trapz(tpr, fpr))
        return abs(auc)  # np.trapz puede dar negativo si fpr decrece

    def compute_all(
        self,
        y_true: Sequence[int],
        y_pred: Sequence[int],
        y_proba: Optional[np.ndarray] = None,
        latencies_ms: Optional[Sequence[float]] = None,
        n_classes: int = N_CLASSES,
    ) -> ClinicalEvaluationResult:
        """Calcula todas las métricas clínicas.

        Args:
            y_true: Etiquetas verdaderas (0-4).
            y_pred: Predicciones del modelo (0-4).
            y_proba: Probabilidades shape (n_samples, n_classes). Opcional.
            latencies_ms: Lista de latencias en ms por muestra. Opcional.
            n_classes: Número de clases (default 5).

        Returns:
            ClinicalEvaluationResult con todas las métricas calculadas.
        """
        y_true_arr = np.array(y_true, dtype=int)
        y_pred_arr = np.array(y_pred, dtype=int)
        n = len(y_true_arr)

        # Métricas globales
        qwk      = self.quadratic_weighted_kappa(y_true_arr, y_pred_arr, n_classes)
        accuracy = float(np.mean(y_true_arr == y_pred_arr))

        # Por clase
        per_class = self.per_class_metrics(y_true_arr, y_pred_arr, y_proba, n_classes)

        # F1 macro y weighted
        supports  = np.array([pc.support for pc in per_class], dtype=float)
        f1_scores = np.array([pc.f1 for pc in per_class])
        macro_f1    = float(np.mean(f1_scores[supports > 0]))
        total_sup   = float(np.sum(supports))
        weighted_f1 = float(
            np.sum(f1_scores * supports) / total_sup
        ) if total_sup > 0 else 0.0

        # AUC-ROC macro
        auc_macro = None
        if y_proba is not None:
            aucs = [pc.auc_roc for pc in per_class if pc.auc_roc is not None and pc.support > 0]
            auc_macro = float(np.mean(aucs)) if aucs else None

        # Matriz de confusión
        cm = self.confusion_matrix(y_true_arr, y_pred_arr, n_classes)

        # Tasa de error adyacente
        adjacent_errors = 0
        total_errors    = 0
        for i in range(n_classes):
            for j in range(n_classes):
                if i != j:
                    total_errors += cm[i, j]
                    if abs(i - j) == 1:
                        adjacent_errors += cm[i, j]
        adj_rate = adjacent_errors / total_errors if total_errors > 0 else 0.0

        # Latencia
        mean_lat = p95_lat = None
        if latencies_ms:
            arr = np.array(latencies_ms, dtype=float)
            mean_lat = float(np.mean(arr))
            p95_lat  = float(np.percentile(arr, 95))

        return ClinicalEvaluationResult(
            qwk=round(qwk, 4),
            accuracy=round(accuracy, 4),
            macro_f1=round(macro_f1, 4),
            weighted_f1=round(weighted_f1, 4),
            n_samples=n,
            per_class=per_class,
            auc_roc_macro=round(auc_macro, 4) if auc_macro is not None else None,
            confusion_matrix=cm,
            adjacent_error_rate=round(adj_rate, 4),
            mean_latency_ms=round(mean_lat, 1) if mean_lat is not None else None,
            p95_latency_ms=round(p95_lat, 1) if p95_lat is not None else None,
        )

    def format_report(self, result: ClinicalEvaluationResult) -> str:
        """Genera reporte de texto completo con todas las métricas.

        Args:
            result: ClinicalEvaluationResult devuelto por compute_all().

        Returns:
            String con reporte formateado para impresión o logs.
        """
        sep = "=" * 55
        lines = [
            sep,
            "  RetinAI Mexico — Reporte de Evaluacion Clinica",
            sep,
            f"  Muestras evaluadas : {result.n_samples}",
            f"  QWK                : {result.qwk:.4f}  (objetivo > 0.85)",
            f"  Accuracy           : {result.accuracy:.4f}  ({result.accuracy*100:.1f}%)",
            f"  F1 macro           : {result.macro_f1:.4f}",
            f"  F1 weighted        : {result.weighted_f1:.4f}",
        ]

        if result.auc_roc_macro is not None:
            lines.append(f"  AUC-ROC macro      : {result.auc_roc_macro:.4f}")
        if result.adjacent_error_rate is not None:
            lines.append(f"  Error adyacente    : {result.adjacent_error_rate:.4f}  (pred a +-1 grado)")
        if result.mean_latency_ms is not None:
            lines.append(f"  Latencia media     : {result.mean_latency_ms:.1f} ms")
            lines.append(f"  Latencia P95       : {result.p95_latency_ms:.1f} ms")

        lines += [
            "",
            "  Metricas por clase ICDR:",
            f"  {'Grado':<5} {'Nombre':<15} {'Support':>7} {'Sensib':>7} {'Especif':>7} {'Precision':>9} {'F1':>6}",
            "  " + "-" * 53,
        ]

        for pc in result.per_class:
            auc_str = f"  AUC={pc.auc_roc:.3f}" if pc.auc_roc else ""
            flag = " <-- CRITICO" if pc.grade in (3, 4) and pc.support > 0 else ""
            lines.append(
                f"  {pc.grade:<5} {pc.name:<15} {pc.support:>7} "
                f"{pc.sensitivity:>7.4f} {pc.specificity:>7.4f} "
                f"{pc.precision:>9.4f} {pc.f1:>6.4f}"
                f"{auc_str}{flag}"
            )

        lines += [
            "",
            f"  Sensib. grados criticos (3-4) : {result.clinically_relevant_sensitivity:.4f}  (objetivo > 0.90)",
            f"  Sensib. casos referibles (>=2) : {result.referral_sensitivity:.4f}  (objetivo > 0.85)",
        ]

        if result.confusion_matrix is not None:
            cm = result.confusion_matrix
            lines += ["", "  Matriz de confusion (real x predicho):"]
            header = "  Real\\Pred " + "".join(f"{g:>6}" for g in range(N_CLASSES))
            lines.append(header)
            for i in range(N_CLASSES):
                row_str = f"  Grado {i}    " + "".join(f"{cm[i,j]:>6}" for j in range(N_CLASSES))
                lines.append(row_str)

        lines.append(sep)
        return "\n".join(lines)


# ─────────────────────────────────────────────
# INSTANCIA GLOBAL
# ─────────────────────────────────────────────

_metrics = ClinicalMetrics()

quadratic_weighted_kappa = _metrics.quadratic_weighted_kappa
compute_all              = _metrics.compute_all
format_report            = _metrics.format_report


# ─────────────────────────────────────────────
# DEMO / TEST RÁPIDO
# ─────────────────────────────────────────────

if __name__ == "__main__":
    rng = np.random.default_rng(42)

    # Simular predicciones con sesgos similares a Ronda 1
    y_true = rng.choice([0, 1, 2, 3, 4], size=366, p=[0.49, 0.09, 0.22, 0.05, 0.15])
    # Simular problema de grado 3: modelo lo predice como 2
    y_pred = y_true.copy()
    mask3  = y_true == 3
    y_pred[mask3] = 2  # grado 3 → predice 2

    metrics = ClinicalMetrics()
    result  = metrics.compute_all(y_true.tolist(), y_pred.tolist())
    print(metrics.format_report(result))
    print(f"\nQWK calculado: {result.qwk}")
    print(f"Sensibilidad grado 3: {result.per_class[3].sensitivity}")
