"""
Verificador de calidad de imágenes de fondo de ojo para RetinAI México v2.

Evalúa tres dimensiones de calidad antes de la inferencia:
  1. Nitidez (Laplaciano): detecta imágenes borrosas
  2. Iluminación (histograma): detecta bajo contraste o sobreexposición
  3. Campo visual (detección de círculo): verifica que la retina sea visible

Score compuesto 0–100. Umbral configurable (no hardcodeado).

Uso:
    checker = FundusQualityChecker(threshold=40.0)
    result = checker.check(pil_image)
    if result.passes:
        # continuar con inferencia
    else:
        print(result.reason)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict

import numpy as np
from PIL import Image


@dataclass
class QualityResult:
    """Resultado de la verificación de calidad de una imagen."""

    score: float                         # Score compuesto [0, 100]
    passes: bool                         # True si score >= threshold
    threshold: float                     # Umbral usado
    sharpness_score: float               # Score de nitidez [0, 100]
    illumination_score: float            # Score de iluminación [0, 100]
    field_score: float                   # Score de campo visual [0, 100]
    details: Dict[str, float] = field(default_factory=dict)
    reason: str = ""                     # Explicación si no pasa


class FundusQualityChecker:
    """
    Verificador de calidad de imágenes de fondo de ojo.

    Combina tres métricas independientes en un score compuesto.
    El umbral es configurable (default 40.0) para adaptarse a
    diferentes contextos clínicos y equipos de retinografía.

    Args:
        threshold: Score mínimo para aprobar [0, 100]. Default 40.0.
        weights: Pesos de cada dimensión (nitidez, iluminación, campo).
                 Default (0.4, 0.3, 0.3).
    """

    def __init__(
        self,
        threshold: float = 40.0,
        weights: tuple = (0.4, 0.3, 0.3),
    ) -> None:
        if abs(sum(weights) - 1.0) > 1e-6:
            raise ValueError(f"Los pesos deben sumar 1.0, recibí {sum(weights)}")
        self.threshold = threshold
        self.weights = weights

    def check(self, image: Image.Image) -> QualityResult:
        """
        Evalúa la calidad de una imagen de fondo de ojo.

        Args:
            image: PIL Image (RGB o escala de grises).

        Returns:
            QualityResult con score compuesto y scores individuales.
        """
        img_gray = np.array(image.convert("L"), dtype=np.float32)

        sharpness = self._sharpness_score(img_gray)
        illumination = self._illumination_score(img_gray)
        field = self._field_score(img_gray)

        w_s, w_i, w_f = self.weights
        composite = w_s * sharpness + w_i * illumination + w_f * field

        passes = composite >= self.threshold

        reason = ""
        if not passes:
            reasons = []
            if sharpness < 30:
                reasons.append(f"imagen borrosa (nitidez={sharpness:.0f})")
            if illumination < 30:
                reasons.append(f"iluminación deficiente (score={illumination:.0f})")
            if field < 30:
                reasons.append(f"campo visual insuficiente (score={field:.0f})")
            reason = "Calidad insuficiente: " + "; ".join(reasons) if reasons else \
                f"Score compuesto {composite:.1f} < umbral {self.threshold}"

        return QualityResult(
            score=round(float(composite), 2),
            passes=passes,
            threshold=self.threshold,
            sharpness_score=round(float(sharpness), 2),
            illumination_score=round(float(illumination), 2),
            field_score=round(float(field), 2),
            details={
                "laplacian_variance": round(float(self._laplacian_variance(img_gray)), 2),
                "mean_intensity": round(float(img_gray.mean()), 2),
                "std_intensity": round(float(img_gray.std()), 2),
            },
            reason=reason,
        )

    # ─────────────────────────────────────────────────────────────────────
    # MÉTRICAS INDIVIDUALES
    # ─────────────────────────────────────────────────────────────────────

    @staticmethod
    def _laplacian_variance(gray: np.ndarray) -> float:
        """Varianza del filtro Laplaciano — mide nitidez."""
        kernel = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float32)
        # Convolución manual 2D con NumPy (sin scipy dependency)
        from numpy.lib.stride_tricks import as_strided

        h, w = gray.shape
        kh, kw = kernel.shape
        pad_h, pad_w = kh // 2, kw // 2

        padded = np.pad(gray, ((pad_h, pad_h), (pad_w, pad_w)), mode="reflect")
        shape = (h, w, kh, kw)
        strides = (padded.strides[0], padded.strides[1],
                   padded.strides[0], padded.strides[1])
        windows = as_strided(padded, shape=shape, strides=strides)
        conv = (windows * kernel).sum(axis=(2, 3))
        return float(conv.var())

    def _sharpness_score(self, gray: np.ndarray) -> float:
        """Score de nitidez [0, 100] basado en varianza del Laplaciano."""
        var = self._laplacian_variance(gray)
        # Normalización empírica: imágenes médicas típicas 50–500
        # < 30 = muy borrosa, > 200 = muy nítida
        score = min(100.0, (var / 150.0) * 100.0)
        return float(score)

    @staticmethod
    def _illumination_score(gray: np.ndarray) -> float:
        """
        Score de iluminación [0, 100].

        Penaliza:
          - Muy oscuras (mean < 30)
          - Sobreexpuestas (mean > 220)
          - Bajo contraste (std < 15)
        """
        mean_val = float(gray.mean())
        std_val = float(gray.std())

        # Score de brillo (óptimo en 60-180)
        if mean_val < 30 or mean_val > 230:
            brightness_score = 0.0
        else:
            # Máximo en ~128, decae en los extremos
            brightness_score = 100.0 * (
                1.0 - abs(mean_val - 128.0) / 128.0
            ) ** 0.5

        # Score de contraste (óptimo std > 40)
        contrast_score = min(100.0, (std_val / 50.0) * 100.0)

        return float(0.6 * brightness_score + 0.4 * contrast_score)

    @staticmethod
    def _field_score(gray: np.ndarray) -> float:
        """
        Score de campo visual [0, 100].

        Verifica que la región central de la imagen tenga contenido
        (no sea completamente negra — indica que la retina es visible).
        Aproximación rápida: porcentaje de píxeles no negros en región central.
        """
        h, w = gray.shape
        # Región central: 60% de la imagen
        cy, cx = h // 2, w // 2
        r = min(h, w) // 3
        y1, y2 = max(0, cy - r), min(h, cy + r)
        x1, x2 = max(0, cx - r), min(w, cx + r)

        center_region = gray[y1:y2, x1:x2]
        if center_region.size == 0:
            return 0.0

        # Porcentaje de píxeles con intensidad > 10 (no negro)
        non_black_ratio = float((center_region > 10).sum() / center_region.size)
        return min(100.0, non_black_ratio * 120.0)  # * 120 para dar margen
