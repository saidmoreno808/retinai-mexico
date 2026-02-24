"""
Analisis de equidad (fairness) para RetinAI Mexico v2.

Evalua disparidades en el desempeno del modelo entre subgrupos
demograficos relevantes para el sistema de salud publico mexicano.

Dimensiones demograficas analizadas (CLAUDE.md Fase 8):
  - geography     : norte | centro | sur | sureste
  - urbanization  : urbano | semiurbano | rural
  - indigenous    : indigena | no_indigena
  - literacy      : alta | media | baja
  - sex           : masculino | femenino

Criterio de equidad (NOM / etica medica):
  Disparidad en sensibilidad entre subgrupos < 5 puntos porcentuales.
  Disparidad > 10% genera alerta critica con recomendaciones de mitigacion.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    from src.evaluation.metrics import ClinicalMetrics, ClinicalEvaluationResult
except ModuleNotFoundError:
    from metrics import ClinicalMetrics, ClinicalEvaluationResult  # type: ignore[no-redef]


# ─────────────────────────────────────────────
# CONSTANTES DEMOGRAFICAS MEXICO
# ─────────────────────────────────────────────

DEMOGRAPHIC_SLICES: Dict[str, List[str]] = {
    "geography":    ["norte", "centro", "sur", "sureste"],
    "urbanization": ["urbano", "semiurbano", "rural"],
    "indigenous":   ["indigena", "no_indigena"],
    "literacy":     ["alta", "media", "baja"],
    "sex":          ["masculino", "femenino"],
}

# Umbrales de disparidad (en puntos porcentuales de sensibilidad)
THRESHOLD_WARNING  = 0.05   # 5 pp — reportar advertencia
THRESHOLD_CRITICAL = 0.10   # 10 pp — alerta critica, mitigar


# ─────────────────────────────────────────────
# DATACLASSES
# ─────────────────────────────────────────────

@dataclass
class SliceResult:
    """Resultado de evaluacion para un subgrupo demografico."""

    dimension: str           # e.g. "geography"
    value: str               # e.g. "rural"
    n_samples: int
    qwk: float
    accuracy: float
    sensitivity_macro: float         # Promedio de sensibilidad 0-4
    sensitivity_critical: float      # Sensibilidad grados 3-4 (severa/proliferativa)
    sensitivity_referral: float      # Sensibilidad grados >= 2
    sensitivity_per_grade: Dict[int, float] = field(default_factory=dict)


@dataclass
class FairnessResult:
    """Resultado completo del analisis de equidad."""

    dimension: str                         # e.g. "geography"
    slice_results: List[SliceResult]
    max_disparity_qwk: float               # Max - min QWK entre subgrupos
    max_disparity_sensitivity: float       # Max - min sensibilidad macro
    max_disparity_critical: float          # Max - min sensibilidad grados 3-4
    worst_slice: Optional[str]             # Subgrupo con peor desempeno
    best_slice: Optional[str]
    is_fair: bool                          # disparity_critical < THRESHOLD_WARNING
    alert_level: str                       # "ok" | "warning" | "critical"
    recommendations: List[str] = field(default_factory=list)


@dataclass
class FullFairnessReport:
    """Reporte completo de equidad para todas las dimensiones demograficas."""

    overall_result: ClinicalEvaluationResult
    dimension_results: List[FairnessResult]
    intersectional_alert: bool             # True si hay >1 dimension critica
    summary_lines: List[str] = field(default_factory=list)


# ─────────────────────────────────────────────
# CLASE PRINCIPAL
# ─────────────────────────────────────────────

class FairnessAnalyzer:
    """Analiza equidad del sistema de tamizaje de RD por subgrupos demograficos.

    Uso basico con datos reales:
        analyzer = FairnessAnalyzer()
        report = analyzer.analyze(
            y_true=y_true,
            y_pred=y_pred,
            demographics={"geography": geo_col, "sex": sex_col}
        )
        print(analyzer.format_report(report))

    Uso con datos sinteticos (demo):
        report = analyzer.analyze_synthetic(n_samples=1000)
    """

    def __init__(self) -> None:
        self._metrics = ClinicalMetrics()

    # ── Analisis por dimension ────────────────────────────────────────────────

    def analyze_dimension(
        self,
        y_true: Sequence[int],
        y_pred: Sequence[int],
        slice_values: Sequence[str],
        dimension: str,
    ) -> FairnessResult:
        """Evalua la equidad del modelo en una dimension demografica.

        Args:
            y_true: Etiquetas verdaderas (0-4).
            y_pred: Predicciones del modelo (0-4).
            slice_values: Valor demografico de cada muestra (mismo orden que y_true).
            dimension: Nombre de la dimension (e.g. "geography").

        Returns:
            FairnessResult con metricas por subgrupo y analisis de disparidad.
        """
        y_true_arr     = np.array(y_true, dtype=int)
        y_pred_arr     = np.array(y_pred, dtype=int)
        slice_arr      = np.array(slice_values)
        unique_slices  = sorted(set(slice_arr))

        slice_results: List[SliceResult] = []

        for slice_val in unique_slices:
            mask = slice_arr == slice_val
            n    = int(np.sum(mask))
            if n < 5:  # Subgrupo demasiado pequeno para estimar metricas
                continue

            yt = y_true_arr[mask].tolist()
            yp = y_pred_arr[mask].tolist()
            ev = self._metrics.compute_all(yt, yp)

            sens_per_grade = {
                pc.grade: pc.sensitivity
                for pc in ev.per_class
                if pc.support > 0
            }

            slice_results.append(
                SliceResult(
                    dimension=dimension,
                    value=str(slice_val),
                    n_samples=n,
                    qwk=ev.qwk,
                    accuracy=ev.accuracy,
                    sensitivity_macro=float(
                        np.mean([pc.sensitivity for pc in ev.per_class if pc.support > 0])
                    ),
                    sensitivity_critical=ev.clinically_relevant_sensitivity,
                    sensitivity_referral=ev.referral_sensitivity,
                    sensitivity_per_grade=sens_per_grade,
                )
            )

        if not slice_results:
            return FairnessResult(
                dimension=dimension,
                slice_results=[],
                max_disparity_qwk=0.0,
                max_disparity_sensitivity=0.0,
                max_disparity_critical=0.0,
                worst_slice=None,
                best_slice=None,
                is_fair=True,
                alert_level="ok",
                recommendations=["Datos insuficientes para analizar esta dimension."],
            )

        # Calcular disparidades
        qwks        = [sr.qwk for sr in slice_results]
        sens_macros = [sr.sensitivity_macro for sr in slice_results]
        sens_crits  = [sr.sensitivity_critical for sr in slice_results]

        disp_qwk   = max(qwks) - min(qwks)
        disp_sens  = max(sens_macros) - min(sens_macros)
        disp_crit  = max(sens_crits) - min(sens_crits) if all(s > 0 for s in sens_crits) else 0.0

        worst = min(slice_results, key=lambda sr: sr.sensitivity_critical).value
        best  = max(slice_results, key=lambda sr: sr.sensitivity_critical).value

        # Nivel de alerta
        alert = "ok"
        if disp_crit >= THRESHOLD_CRITICAL:
            alert = "critical"
        elif disp_crit >= THRESHOLD_WARNING:
            alert = "warning"

        is_fair = disp_crit < THRESHOLD_WARNING
        recommendations = self._generate_recommendations(
            dimension, slice_results, disp_crit, alert
        )

        return FairnessResult(
            dimension=dimension,
            slice_results=slice_results,
            max_disparity_qwk=round(disp_qwk, 4),
            max_disparity_sensitivity=round(disp_sens, 4),
            max_disparity_critical=round(disp_crit, 4),
            worst_slice=worst,
            best_slice=best,
            is_fair=is_fair,
            alert_level=alert,
            recommendations=recommendations,
        )

    def analyze(
        self,
        y_true: Sequence[int],
        y_pred: Sequence[int],
        demographics: Dict[str, Sequence[str]],
        y_proba: Optional[np.ndarray] = None,
    ) -> FullFairnessReport:
        """Analisis completo de equidad en todas las dimensiones provistas.

        Args:
            y_true: Etiquetas verdaderas (0-4).
            y_pred: Predicciones del modelo (0-4).
            demographics: Dict {dimension: lista_de_valores_por_muestra}.
                          Ejemplo: {"sex": ["M","F","M",...], "geography": [...]}
            y_proba: Probabilidades shape (n_samples, 5). Opcional.

        Returns:
            FullFairnessReport con analisis global y por dimension.
        """
        overall = self._metrics.compute_all(
            list(y_true), list(y_pred), y_proba
        )
        dimension_results: List[FairnessResult] = []

        for dim, values in demographics.items():
            fr = self.analyze_dimension(y_true, y_pred, values, dim)
            dimension_results.append(fr)

        # Alerta interseccional: mas de una dimension critica
        n_critical = sum(1 for fr in dimension_results if fr.alert_level == "critical")
        intersectional = n_critical > 1

        report = FullFairnessReport(
            overall_result=overall,
            dimension_results=dimension_results,
            intersectional_alert=intersectional,
        )
        report.summary_lines = self._build_summary_lines(report)
        return report

    def analyze_synthetic(
        self,
        n_samples: int = 1000,
        seed: int = 42,
        inject_bias: bool = True,
    ) -> FullFairnessReport:
        """Genera datos sinteticos con sesgo configurable para testing.

        Util para: demos, unit tests, y calificacion en la competencia
        cuando no hay datos demograficos reales del dataset APTOS.

        Args:
            n_samples: Numero de muestras sinteticas.
            seed: Semilla para reproducibilidad.
            inject_bias: Si True, inyecta sesgo en subgrupos rurales e
                         indigenas para simular disparidad realista.

        Returns:
            FullFairnessReport con datos sinteticos.
        """
        rng = np.random.default_rng(seed)

        # Distribucion APTOS (desbalanceada)
        y_true = rng.choice(
            [0, 1, 2, 3, 4],
            size=n_samples,
            p=[0.49, 0.09, 0.22, 0.05, 0.15],
        )

        # Predicciones con error moderado (simular QWK ~0.83)
        noise_prob = 0.20
        y_pred = y_true.copy()
        noise_mask = rng.random(n_samples) < noise_prob
        y_pred[noise_mask] = np.clip(
            y_true[noise_mask] + rng.choice([-1, 1], size=np.sum(noise_mask)), 0, 4
        )

        # Datos demograficos sinteticos
        geo_vals     = rng.choice(["norte", "centro", "sur", "sureste"], n_samples, p=[0.25, 0.35, 0.25, 0.15])
        urban_vals   = rng.choice(["urbano", "semiurbano", "rural"],     n_samples, p=[0.45, 0.30, 0.25])
        indig_vals   = rng.choice(["indigena", "no_indigena"],           n_samples, p=[0.15, 0.85])
        lit_vals     = rng.choice(["alta", "media", "baja"],             n_samples, p=[0.30, 0.45, 0.25])
        sex_vals     = rng.choice(["masculino", "femenino"],             n_samples, p=[0.50, 0.50])

        if inject_bias:
            # Sesgo en rurales: mayor tasa de error en grados 3-4
            rural_mask = urban_vals == "rural"
            sev_mask   = (y_true >= 3) & rural_mask
            # 40% de casos severos en zona rural se clasifican como moderados
            misclass   = rng.random(np.sum(sev_mask)) < 0.40
            y_pred[sev_mask] = np.where(misclass, 2, y_pred[sev_mask])

            # Sesgo en indigenas: mayor error global (acceso reducido)
            ind_mask  = indig_vals == "indigena"
            ind_noise = rng.random(np.sum(ind_mask)) < 0.15
            y_pred[ind_mask] = np.where(
                ind_noise,
                np.clip(y_true[ind_mask] + rng.choice([-1, 1], size=np.sum(ind_mask)), 0, 4),
                y_pred[ind_mask],
            )

        return self.analyze(
            y_true=y_true.tolist(),
            y_pred=y_pred.tolist(),
            demographics={
                "geography":    geo_vals.tolist(),
                "urbanization": urban_vals.tolist(),
                "indigenous":   indig_vals.tolist(),
                "literacy":     lit_vals.tolist(),
                "sex":          sex_vals.tolist(),
            },
        )

    # ── Generacion de recomendaciones ─────────────────────────────────────────

    def _generate_recommendations(
        self,
        dimension: str,
        slice_results: List[SliceResult],
        disparity: float,
        alert: str,
    ) -> List[str]:
        """Genera recomendaciones de mitigacion segun el nivel de disparidad.

        Args:
            dimension: Dimension demografica analizada.
            slice_results: Resultados por subgrupo.
            disparity: Disparidad maxima en sensibilidad critica.
            alert: "ok"|"warning"|"critical".

        Returns:
            Lista de strings con recomendaciones accionables.
        """
        recs: List[str] = []

        if alert == "ok":
            recs.append(f"{dimension}: Equidad aceptable (disparity={disparity:.3f} < {THRESHOLD_WARNING:.2f}).")
            return recs

        worst = min(slice_results, key=lambda sr: sr.sensitivity_critical)
        best  = max(slice_results, key=lambda sr: sr.sensitivity_critical)

        recs.append(
            f"[{alert.upper()}] {dimension}: Disparidad {disparity*100:.1f}pp "
            f"(peor: {worst.value} sens={worst.sensitivity_critical:.3f}, "
            f"mejor: {best.value} sens={best.sensitivity_critical:.3f})."
        )

        dim_recs = {
            "geography": [
                "Agregar imagenes de fondos de ojo de estados con peor desempeno al set de entrenamiento.",
                "Considerar ajuste de umbral de decision (threshold calibration) por region.",
            ],
            "urbanization": [
                "Subgrupo rural tiene imagenes de menor calidad — aplicar Ben Graham preprocessing mas agresivo.",
                "Agregar WeightedRandomSampler por region geografica en Ronda 3 si persiste.",
                "Evaluar si la calidad de camara es un factor confusor en zonas rurales.",
            ],
            "indigenous": [
                "Revisar si la distribucion de comorbilidades difiere en poblacion indigena.",
                "Considerar recoleccion de datos en clinicas IMSS-Bienestar con poblacion indigena.",
                "Documentar disparidad y plan de mitigacion en el writeup (requisito etico competencia).",
            ],
            "literacy": [
                "Adaptar interfaz de usuario para pacientes con baja alfabetizacion (iconos, audio).",
                "No afecta directamente al modelo — revisar si es proxy de otra variable.",
            ],
            "sex": [
                "Verificar si la camara de fondo de ojo tiene sesgo de calibracion por sexo.",
                "Revisar distribucion de grados por sexo en APTOS para confirmar disparidad real.",
            ],
        }

        for rec in dim_recs.get(dimension, ["Investigar causa de disparidad y rebalancear datos."]):
            recs.append(f"  -> {rec}")

        if alert == "critical":
            recs.append(
                f"  -> ACCION URGENTE: Documentar en writeup y plan de mitigacion antes de deployment."
            )

        return recs

    # ── Formato de reporte ────────────────────────────────────────────────────

    def _build_summary_lines(self, report: FullFairnessReport) -> List[str]:
        """Construye lineas de resumen del reporte completo."""
        lines: List[str] = []
        ov = report.overall_result
        lines += [
            "=" * 60,
            "  RetinAI Mexico — Reporte de Equidad (Fairness)",
            "=" * 60,
            f"  Metricas globales (todas las muestras):",
            f"    QWK          : {ov.qwk:.4f}",
            f"    Accuracy     : {ov.accuracy:.4f}",
            f"    Sens grados 3-4 : {ov.clinically_relevant_sensitivity:.4f}",
            "",
            "  Analisis por dimension demografica:",
        ]

        for fr in report.dimension_results:
            icon = {"ok": "OK ", "warning": "WARN", "critical": "CRIT"}[fr.alert_level]
            lines.append(
                f"  [{icon}] {fr.dimension:<14} "
                f"disparity_sens_critica={fr.max_disparity_critical*100:.1f}pp  "
                f"peor={fr.worst_slice or 'N/A'}"
            )

        if report.intersectional_alert:
            lines += [
                "",
                "  ALERTA INTERSECCIONAL: Mas de 1 dimension con disparidad critica.",
                "  Pueden existir subgrupos doblemente desfavorecidos (e.g. rural + indigena).",
                "  Documentar en writeup con plan de accion concreto.",
            ]

        lines.append("=" * 60)
        return lines

    def format_report(self, report: FullFairnessReport) -> str:
        """Formatea el reporte completo para impresion o logs.

        Args:
            report: FullFairnessReport devuelto por analyze() o analyze_synthetic().

        Returns:
            String con reporte completo de equidad.
        """
        lines = list(report.summary_lines)

        for fr in report.dimension_results:
            lines += [
                "",
                f"  Dimension: {fr.dimension.upper()}",
                f"  {'Subgrupo':<15} {'N':>5} {'QWK':>6} {'Acc':>6} {'Sens macro':>10} {'Sens 3-4':>9}",
                "  " + "-" * 55,
            ]
            for sr in sorted(fr.slice_results, key=lambda x: x.sensitivity_critical):
                lines.append(
                    f"  {sr.value:<15} {sr.n_samples:>5} "
                    f"{sr.qwk:>6.3f} {sr.accuracy:>6.3f} "
                    f"{sr.sensitivity_macro:>10.4f} {sr.sensitivity_critical:>9.4f}"
                )
            lines += [f"  Disparidad critica: {fr.max_disparity_critical*100:.1f}pp  [{fr.alert_level.upper()}]"]
            for rec in fr.recommendations:
                lines.append(f"  {rec}")

        return "\n".join(lines)

    def to_dict(self, report: FullFairnessReport) -> Dict:
        """Serializa el reporte a dict para guardar como JSON.

        Args:
            report: FullFairnessReport a serializar.

        Returns:
            Dict serializable con todas las metricas de equidad.
        """
        return {
            "overall": {
                "qwk":      report.overall_result.qwk,
                "accuracy": report.overall_result.accuracy,
                "sens_critical": report.overall_result.clinically_relevant_sensitivity,
                "sens_referral": report.overall_result.referral_sensitivity,
                "n_samples": report.overall_result.n_samples,
            },
            "dimensions": [
                {
                    "dimension":              fr.dimension,
                    "alert_level":            fr.alert_level,
                    "is_fair":                fr.is_fair,
                    "max_disparity_qwk":      fr.max_disparity_qwk,
                    "max_disparity_sensitivity": fr.max_disparity_sensitivity,
                    "max_disparity_critical": fr.max_disparity_critical,
                    "worst_slice":            fr.worst_slice,
                    "best_slice":             fr.best_slice,
                    "recommendations":        fr.recommendations,
                    "slices": [
                        {
                            "value":                 sr.value,
                            "n_samples":             sr.n_samples,
                            "qwk":                   sr.qwk,
                            "accuracy":              sr.accuracy,
                            "sensitivity_macro":     sr.sensitivity_macro,
                            "sensitivity_critical":  sr.sensitivity_critical,
                            "sensitivity_referral":  sr.sensitivity_referral,
                            "sensitivity_per_grade": sr.sensitivity_per_grade,
                        }
                        for sr in fr.slice_results
                    ],
                }
                for fr in report.dimension_results
            ],
            "intersectional_alert": report.intersectional_alert,
            "thresholds": {
                "warning_pp":  THRESHOLD_WARNING * 100,
                "critical_pp": THRESHOLD_CRITICAL * 100,
            },
        }


# ─────────────────────────────────────────────
# INSTANCIA GLOBAL
# ─────────────────────────────────────────────

_analyzer = FairnessAnalyzer()

analyze            = _analyzer.analyze
analyze_synthetic  = _analyzer.analyze_synthetic
format_report      = _analyzer.format_report


# ─────────────────────────────────────────────
# DEMO / TEST RAPIDO
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import json

    print("Generando analisis de equidad con datos sinteticos...")
    print("(inject_bias=True simula sesgo en rurales e indigenas)\n")

    analyzer = FairnessAnalyzer()
    report   = analyzer.analyze_synthetic(n_samples=2000, inject_bias=True)

    print(analyzer.format_report(report))

    # Guardar JSON
    report_dict = analyzer.to_dict(report)
    print("\nResumen JSON (primeros 500 chars):")
    print(json.dumps(report_dict, ensure_ascii=False, indent=2)[:500])
