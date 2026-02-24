"""
Conversor LiteRT/TFLite para modelos de visión de RetinAI México.

Pipeline de conversión: PyTorch → ONNX → TFLite (LiteRT).

Flujo recomendado para Android/iOS:
    1. Exportar BenGraham + MedSigLIP a ONNX con `export_siglip_onnx()`
    2. Convertir ONNX → TFLite con `onnx_to_tflite()`
    3. Cuantizar el TFLite con `quantize_tflite()`
    4. Verificar con `verify_tflite()`

Alternativa CPU-only con torch.jit:
    - `export_torchscript()` genera un .pt ejecutable sin dependencias torch.
    - Útil para clínicas con laptops Windows/Linux sin GPU.

Notas:
    - MedGemma 4B es demasiado grande para edge directo; usar el ensemble
      SigLIP únicamente (modo SIGLIP_ONLY) para edge deployment.
    - El benchmark comparativo está en `edge/benchmark.py`.
"""
from __future__ import annotations

import logging
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


@dataclass
class ConversionResult:
    """Resultado de una conversión de modelo."""

    source_path: str
    output_path: str
    format: str                       # "onnx" | "tflite" | "torchscript"
    input_shape: Tuple                # (B, C, H, W) o None
    output_size_mb: float
    quantized: bool = False
    quantization_bits: int = 32       # 32=float, 16=float16, 8=int8
    verified: bool = False
    notes: List[str] = field(default_factory=list)


class LiteRTConverter:
    """
    Convierte modelos PyTorch de RetinAI a formatos edge (ONNX / TFLite / TorchScript).

    Args:
        model_path: Ruta al modelo fuente (directorio o archivo .pt/.pth).
        output_dir: Directorio donde guardar los artefactos convertidos.
        image_size: Resolución de entrada (H, W). Default: 384x384 (MedSigLIP).
    """

    def __init__(
        self,
        model_path: str = "models/medsiglip",
        output_dir: str = "models/edge",
        image_size: Tuple[int, int] = (384, 384),
    ) -> None:
        self.model_path = model_path
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.image_size = image_size
        self._model = None
        self._processor = None

    # ─────────────────────────────────────────────────────────────────────
    # EXPORT ONNX
    # ─────────────────────────────────────────────────────────────────────

    def export_siglip_onnx(
        self,
        output_name: str = "medsiglip_vision.onnx",
        opset: int = 17,
        dynamic_axes: bool = True,
    ) -> ConversionResult:
        """
        Exporta únicamente el vision encoder de SigLIP a formato ONNX.

        Solo se exporta el vision encoder (no el texto) porque en edge
        las etiquetas de texto son fijas y sus embeddings se pre-calculan.

        Args:
            output_name: Nombre del archivo ONNX de salida.
            opset: Versión del opset ONNX (>=17 recomendado para ViT).
            dynamic_axes: Si True, exporta con batch size dinámico.

        Returns:
            ConversionResult con path y metadatos del artefacto.
        """
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("torch no disponible — instalar con: pip install torch") from exc

        self._ensure_model()
        output_path = self.output_dir / output_name

        h, w = self.image_size
        dummy_input = torch.randn(1, 3, h, w)

        # Extraer solo el vision model para exportación
        vision_model = self._model.vision_model
        vision_model.eval()

        axes = {"pixel_values": {0: "batch"}, "last_hidden_state": {0: "batch"}} if dynamic_axes else {}

        with torch.no_grad():
            torch.onnx.export(
                vision_model,
                {"pixel_values": dummy_input},
                str(output_path),
                opset_version=opset,
                input_names=["pixel_values"],
                output_names=["last_hidden_state"],
                dynamic_axes=axes,
                do_constant_folding=True,
            )

        size_mb = output_path.stat().st_size / 1024 / 1024
        logger.info(f"ONNX exportado: {output_path} ({size_mb:.1f} MB)")

        return ConversionResult(
            source_path=str(self.model_path),
            output_path=str(output_path),
            format="onnx",
            input_shape=(1, 3, h, w),
            output_size_mb=round(size_mb, 2),
            notes=[f"opset={opset}", "vision_encoder_only", "text_embeddings_precomputed"],
        )

    # ─────────────────────────────────────────────────────────────────────
    # ONNX → TFLITE
    # ─────────────────────────────────────────────────────────────────────

    def onnx_to_tflite(
        self,
        onnx_path: str,
        output_name: str = "medsiglip_vision.tflite",
    ) -> ConversionResult:
        """
        Convierte un modelo ONNX a TFLite usando onnx-tf.

        Requiere: pip install onnx onnx-tf tensorflow

        Args:
            onnx_path: Ruta al archivo ONNX de entrada.
            output_name: Nombre del TFLite de salida.

        Returns:
            ConversionResult con path y metadatos.
        """
        try:
            import onnx
            import onnx_tf
            import tensorflow as tf
        except ImportError as exc:
            raise RuntimeError(
                "Instalar dependencias: pip install onnx onnx-tf tensorflow"
            ) from exc

        output_path = self.output_dir / output_name

        # ONNX → TF SavedModel (en directorio temporal)
        with tempfile.TemporaryDirectory() as tmp_dir:
            saved_model_dir = os.path.join(tmp_dir, "saved_model")
            onnx_model = onnx.load(onnx_path)
            tf_rep = onnx_tf.backend.prepare(onnx_model)
            tf_rep.export_graph(saved_model_dir)

            # TF SavedModel → TFLite
            converter = tf.lite.TFLiteConverter.from_saved_model(saved_model_dir)
            converter.target_spec.supported_ops = [
                tf.lite.OpsSet.TFLITE_BUILTINS,
                tf.lite.OpsSet.SELECT_TF_OPS,
            ]
            tflite_model = converter.convert()

        with open(output_path, "wb") as f:
            f.write(tflite_model)

        size_mb = output_path.stat().st_size / 1024 / 1024
        logger.info(f"TFLite exportado: {output_path} ({size_mb:.1f} MB)")

        return ConversionResult(
            source_path=onnx_path,
            output_path=str(output_path),
            format="tflite",
            input_shape=None,  # se obtiene del modelo onnx origen
            output_size_mb=round(size_mb, 2),
            notes=["float32", "via_onnx_tf"],
        )

    # ─────────────────────────────────────────────────────────────────────
    # CUANTIZACIÓN TFLITE
    # ─────────────────────────────────────────────────────────────────────

    def quantize_tflite(
        self,
        tflite_path: str,
        bits: int = 8,
        output_name: Optional[str] = None,
        representative_images: Optional[List[Image.Image]] = None,
    ) -> ConversionResult:
        """
        Cuantiza un TFLite de float32 a int8 o float16.

        Para int8 con cuantización completa se requieren imágenes representativas.
        Para float16 no se necesita dataset de calibración.

        Args:
            tflite_path: Path al TFLite float32 de entrada.
            bits: 8 (INT8) o 16 (float16). Default: 8.
            output_name: Nombre del archivo de salida. Auto si None.
            representative_images: Lista de PIL Images para calibración INT8.

        Returns:
            ConversionResult con path al modelo cuantizado.
        """
        try:
            import tensorflow as tf
        except ImportError as exc:
            raise RuntimeError("Instalar tensorflow: pip install tensorflow") from exc

        if output_name is None:
            stem = Path(tflite_path).stem
            output_name = f"{stem}_int{bits}.tflite"
        output_path = self.output_dir / output_name

        converter = tf.lite.TFLiteConverter.from_saved_model  # placeholder
        # Convertir desde flatbuffer directamente
        converter = tf.lite.TFLiteConverter.from_file(tflite_path) if hasattr(
            tf.lite.TFLiteConverter, "from_file"
        ) else None

        if converter is None:
            # Fallback: cargar como SavedModel primero
            raise RuntimeError(
                "TFLiteConverter.from_file no disponible en esta versión de TF. "
                "Usar quantize_dynamic() del ModelQuantizer (PyTorch) como alternativa."
            )

        if bits == 16:
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
            converter.target_spec.supported_types = [tf.float16]
        else:
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
            if representative_images:
                h, w = self.image_size
                imgs_array = [
                    np.array(img.resize((w, h)), dtype=np.float32)[np.newaxis] / 255.0
                    for img in representative_images[:50]
                ]
                def representative_dataset():
                    for arr in imgs_array:
                        yield [arr]
                converter.representative_dataset = representative_dataset
                converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
                converter.inference_input_type = tf.int8
                converter.inference_output_type = tf.int8

        tflite_model = converter.convert()
        with open(output_path, "wb") as f:
            f.write(tflite_model)

        size_mb = output_path.stat().st_size / 1024 / 1024
        return ConversionResult(
            source_path=tflite_path,
            output_path=str(output_path),
            format="tflite",
            input_shape=None,
            output_size_mb=round(size_mb, 2),
            quantized=True,
            quantization_bits=bits,
            notes=[f"int{bits}_quantized"],
        )

    # ─────────────────────────────────────────────────────────────────────
    # TORCHSCRIPT (alternativa sin TF)
    # ─────────────────────────────────────────────────────────────────────

    def export_torchscript(
        self,
        output_name: str = "medsiglip_vision.pt",
        quantize_dynamic: bool = True,
    ) -> ConversionResult:
        """
        Exporta el vision encoder de SigLIP como TorchScript (.pt).

        Ventajas sobre TFLite:
        - No requiere TensorFlow
        - Funciona con libtorch en C++ (Android NDK)
        - Cuantización dinámica INT8 opcional

        Args:
            output_name: Nombre del archivo .pt de salida.
            quantize_dynamic: Si True, aplica cuantización dinámica INT8.

        Returns:
            ConversionResult con path y metadatos.
        """
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("torch no disponible") from exc

        self._ensure_model()
        output_path = self.output_dir / output_name

        h, w = self.image_size
        dummy_input = torch.randn(1, 3, h, w)

        vision_model = self._model.vision_model
        vision_model.eval()

        with torch.no_grad():
            traced = torch.jit.trace(vision_model, {"pixel_values": dummy_input})

        if quantize_dynamic:
            import torch.quantization
            traced = torch.quantization.quantize_dynamic(
                traced, {torch.nn.Linear}, dtype=torch.qint8
            )

        torch.jit.save(traced, str(output_path))
        size_mb = output_path.stat().st_size / 1024 / 1024
        bits = 8 if quantize_dynamic else 32

        logger.info(f"TorchScript exportado: {output_path} ({size_mb:.1f} MB)")

        return ConversionResult(
            source_path=str(self.model_path),
            output_path=str(output_path),
            format="torchscript",
            input_shape=(1, 3, h, w),
            output_size_mb=round(size_mb, 2),
            quantized=quantize_dynamic,
            quantization_bits=bits,
            notes=["vision_encoder_only", "libtorch_compatible"],
        )

    # ─────────────────────────────────────────────────────────────────────
    # VERIFICACIÓN TFLITE
    # ─────────────────────────────────────────────────────────────────────

    def verify_tflite(
        self, tflite_path: str, test_image: Optional[Image.Image] = None
    ) -> bool:
        """
        Verifica que un TFLite puede cargar y correr inferencia.

        Args:
            tflite_path: Path al archivo .tflite a verificar.
            test_image: PIL Image de prueba. Si None, usa ruido aleatorio.

        Returns:
            True si la inferencia se completó sin errores.
        """
        try:
            import tensorflow as tf
        except ImportError:
            logger.warning("tensorflow no disponible — verificación omitida")
            return False

        try:
            interpreter = tf.lite.Interpreter(model_path=tflite_path)
            interpreter.allocate_tensors()

            input_details = interpreter.get_input_details()
            output_details = interpreter.get_output_details()

            # Preparar input
            input_shape = input_details[0]["shape"]
            if test_image is not None:
                h, w = input_shape[2], input_shape[3]
                arr = np.array(test_image.resize((w, h)), dtype=np.float32)
                arr = arr.transpose(2, 0, 1)[np.newaxis] / 255.0
            else:
                arr = np.random.randn(*input_shape).astype(np.float32)

            interpreter.set_tensor(input_details[0]["index"], arr)
            interpreter.invoke()
            output = interpreter.get_tensor(output_details[0]["index"])

            logger.info(
                f"TFLite verificado OK: input={input_shape}, output={output.shape}"
            )
            return True

        except Exception as e:
            logger.error(f"Verificación TFLite falló: {e}")
            return False

    # ─────────────────────────────────────────────────────────────────────
    # HELPER: pre-calcular embeddings de texto para edge
    # ─────────────────────────────────────────────────────────────────────

    def precompute_text_embeddings(
        self,
        labels: Optional[List[str]] = None,
        output_name: str = "dr_text_embeddings.npy",
    ) -> str:
        """
        Pre-calcula embeddings de texto para las 5 clases DR.

        En edge, el text encoder NO se exporta (demasiado pesado para móvil).
        En cambio, sus embeddings se pre-calculan una vez y se guardan como .npy.
        En tiempo de inferencia, solo se computa la similitud coseno entre
        el embedding de imagen y estos vectores fijos.

        Args:
            labels: Etiquetas de texto para las 5 clases. Default: en inglés.
            output_name: Nombre del archivo .npy de salida.

        Returns:
            Path al archivo .npy generado.
        """
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("torch no disponible") from exc

        if labels is None:
            labels = [
                "no diabetic retinopathy",
                "mild diabetic retinopathy",
                "moderate diabetic retinopathy",
                "severe diabetic retinopathy",
                "proliferative diabetic retinopathy",
            ]

        self._ensure_model()
        output_path = self.output_dir / output_name

        device = next(self._model.parameters()).device
        inputs = self._processor(
            text=labels,
            return_tensors="pt",
            padding=True,
        )
        with torch.no_grad():
            text_out = self._model.text_model(
                input_ids=inputs["input_ids"].to(device),
                attention_mask=inputs["attention_mask"].to(device),
            )
            # Pool y proyectar
            text_embeds = self._model.text_projection(
                text_out.pooler_output
            )
            # Normalizar
            text_embeds = text_embeds / text_embeds.norm(dim=-1, keepdim=True)

        embeddings_np = text_embeds.cpu().numpy()
        np.save(str(output_path), embeddings_np)
        logger.info(
            f"Embeddings de texto guardados: {output_path} shape={embeddings_np.shape}"
        )
        return str(output_path)

    # ─────────────────────────────────────────────────────────────────────
    # LAZY MODEL LOAD
    # ─────────────────────────────────────────────────────────────────────

    def _ensure_model(self) -> None:
        """Carga SigLIP si no está disponible."""
        if self._model is not None:
            return

        try:
            import torch
            from transformers import SiglipModel, SiglipProcessor
        except ImportError as exc:
            raise RuntimeError(
                "Instalar: pip install torch transformers"
            ) from exc

        source = (
            str(self.model_path)
            if Path(self.model_path).exists()
            else "google/siglip-so400m-patch14-384"
        )
        device = "cuda" if __import__("torch").cuda.is_available() else "cpu"

        self._processor = SiglipProcessor.from_pretrained(source)
        self._model = SiglipModel.from_pretrained(source).to(device)
        self._model.eval()
        logger.info(f"LiteRTConverter: modelo cargado desde {source}")


# ─────────────────────────────────────────────────────────────────────────────
# CLI mínimo
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    """Punto de entrada CLI para conversión batch."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Conversor LiteRT/TFLite para RetinAI México"
    )
    parser.add_argument("--model-path", default="models/medsiglip")
    parser.add_argument("--output-dir", default="models/edge")
    parser.add_argument(
        "--format",
        choices=["onnx", "torchscript", "embeddings"],
        default="torchscript",
    )
    parser.add_argument("--quantize", action="store_true", default=True)
    args = parser.parse_args()

    converter = LiteRTConverter(
        model_path=args.model_path,
        output_dir=args.output_dir,
    )

    if args.format == "onnx":
        result = converter.export_siglip_onnx()
    elif args.format == "torchscript":
        result = converter.export_torchscript(quantize_dynamic=args.quantize)
    else:
        path = converter.precompute_text_embeddings()
        print(f"Embeddings guardados en: {path}")
        return

    print(f"Conversion completada:")
    print(f"  Output: {result.output_path}")
    print(f"  Tamano: {result.output_size_mb:.1f} MB")
    print(f"  Cuantizado: {result.quantized} ({result.quantization_bits}-bit)")
    print(f"  Notas: {result.notes}")


if __name__ == "__main__":
    main()
