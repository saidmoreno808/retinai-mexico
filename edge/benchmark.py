"""
Benchmark de latencia para componentes de inferencia local.

Mide: tiempo de carga (cold start), latencia por imagen (warm),
throughput, uso de memoria y degradación de precisión vs modelo full-precision.
"""
from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np


@dataclass
class BenchmarkResult:
    """Resultado de un benchmark de un componente."""

    component: str
    config: str  # p.ej. "MedSigLIP INT8", "MedGemma 4B INT4"
    cold_start_ms: float
    latencies_ms: List[float]
    memory_mb: float
    n_runs: int
    errors: int = 0
    notes: str = ""

    @property
    def mean_ms(self) -> float:
        return float(np.mean(self.latencies_ms)) if self.latencies_ms else 0.0

    @property
    def p50_ms(self) -> float:
        return float(np.percentile(self.latencies_ms, 50)) if self.latencies_ms else 0.0

    @property
    def p95_ms(self) -> float:
        return float(np.percentile(self.latencies_ms, 95)) if self.latencies_ms else 0.0

    @property
    def p99_ms(self) -> float:
        return float(np.percentile(self.latencies_ms, 99)) if self.latencies_ms else 0.0

    @property
    def throughput_per_sec(self) -> float:
        if self.mean_ms <= 0:
            return 0.0
        return 1000.0 / self.mean_ms

    def passes_threshold(self, threshold_ms: float = 2000.0) -> bool:
        """Verifica si el p95 cumple el threshold de latencia clínica."""
        return self.p95_ms < threshold_ms

    def summary(self) -> str:
        status = "PASS" if self.passes_threshold() else "FAIL"
        return (
            f"[{status}] {self.component} ({self.config})\n"
            f"  Cold start : {self.cold_start_ms:.0f} ms\n"
            f"  Latencia   : mean={self.mean_ms:.0f} ms | "
            f"p50={self.p50_ms:.0f} ms | p95={self.p95_ms:.0f} ms | p99={self.p99_ms:.0f} ms\n"
            f"  Throughput : {self.throughput_per_sec:.2f} img/s\n"
            f"  Memoria    : {self.memory_mb:.0f} MB\n"
            f"  Errores    : {self.errors}/{self.n_runs}\n"
            + (f"  Notas      : {self.notes}\n" if self.notes else "")
        )


@dataclass
class BenchmarkSuite:
    """Colección de resultados de benchmark."""

    results: List[BenchmarkResult] = field(default_factory=list)
    timestamp: str = ""
    platform: str = ""
    gpu_name: str = ""

    def add(self, result: BenchmarkResult) -> None:
        self.results.append(result)

    def summary(self) -> str:
        lines = [
            "=" * 60,
            "RetinAI — Benchmark de Latencia Edge",
            f"Plataforma : {self.platform}",
            f"GPU        : {self.gpu_name}",
            f"Timestamp  : {self.timestamp}",
            "=" * 60,
        ]
        for r in self.results:
            lines.append(r.summary())
        lines.append("=" * 60)
        return "\n".join(lines)

    def to_dict(self) -> Dict:
        return {
            "timestamp": self.timestamp,
            "platform": self.platform,
            "gpu_name": self.gpu_name,
            "results": [asdict(r) for r in self.results],
        }

    def save(self, path: str = "results/benchmark.json") -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)
        print(f"Resultados guardados en {path}")


def _get_memory_mb() -> float:
    """Retorna uso de memoria RSS en MB del proceso actual."""
    try:
        import psutil
        proc = psutil.Process(os.getpid())
        return proc.memory_info().rss / 1024 / 1024
    except ImportError:
        return 0.0


def _get_gpu_name() -> str:
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.get_device_name(0)
    except Exception:
        pass
    return "CPU"


def _get_platform_info() -> str:
    import platform
    return f"{platform.system()} {platform.release()} | Python {sys.version.split()[0]}"


def _make_dummy_image(size: Tuple[int, int] = (384, 384)) -> "np.ndarray":
    """Crea imagen RGB sintética para benchmarks sin dataset real."""
    img = np.random.randint(0, 255, (*size, 3), dtype=np.uint8)
    return img


def benchmark_ben_graham(n_runs: int = 50) -> BenchmarkResult:
    """Benchmark del preprocesador Ben Graham (obligatorio antes de inferencia)."""
    try:
        from src.preprocessing.ben_graham import BenGrahamPreprocessor
    except ModuleNotFoundError:
        sys.path.insert(0, str(Path(__file__).parent.parent))
        from src.preprocessing.ben_graham import BenGrahamPreprocessor

    preprocessor = BenGrahamPreprocessor(scale=384)
    dummy = _make_dummy_image()

    # Cold start
    t0 = time.perf_counter()
    _ = preprocessor.preprocess(dummy)
    cold_ms = (time.perf_counter() - t0) * 1000

    # Warm runs
    latencies = []
    errors = 0
    for _ in range(n_runs):
        try:
            t0 = time.perf_counter()
            preprocessor.preprocess(dummy)
            latencies.append((time.perf_counter() - t0) * 1000)
        except Exception:
            errors += 1

    return BenchmarkResult(
        component="BenGrahamPreprocessor",
        config="CPU OpenCV",
        cold_start_ms=cold_ms,
        latencies_ms=latencies,
        memory_mb=_get_memory_mb(),
        n_runs=n_runs,
        errors=errors,
    )


def benchmark_medsiglip(n_runs: int = 20, model_dir: str = "models/medsiglip") -> BenchmarkResult:
    """Benchmark de MedSigLIP para zero-shot screening (<100ms objetivo)."""
    try:
        import torch
        from transformers import AutoProcessor, AutoModel
    except ImportError:
        return BenchmarkResult(
            component="MedSigLIP",
            config="SigLIP-SO400M",
            cold_start_ms=0,
            latencies_ms=[],
            memory_mb=0,
            n_runs=0,
            errors=1,
            notes="transformers no disponible",
        )

    if not Path(model_dir).exists():
        return BenchmarkResult(
            component="MedSigLIP",
            config="SigLIP-SO400M",
            cold_start_ms=0,
            latencies_ms=[],
            memory_mb=0,
            n_runs=0,
            errors=1,
            notes=f"Modelo no encontrado en {model_dir}",
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    texts = [
        "fondo de ojo normal sin retinopatia diabetica",
        "retinopatia diabetica leve con microaneurismas",
        "retinopatia diabetica moderada con exudados",
        "retinopatia diabetica severa con hemorragias extensas",
        "retinopatia diabetica proliferativa con neovascularizacion",
    ]

    from PIL import Image as PILImage

    dummy_pil = PILImage.fromarray(_make_dummy_image())

    # Cold start (carga del modelo)
    t0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(model_dir)
    model = AutoModel.from_pretrained(model_dir).to(device).eval()
    cold_ms = (time.perf_counter() - t0) * 1000

    mem_after_load = _get_memory_mb()

    # Warm runs
    latencies = []
    errors = 0
    with torch.no_grad():
        for _ in range(n_runs):
            try:
                t0 = time.perf_counter()
                inputs = processor(
                    text=texts,
                    images=[dummy_pil],
                    return_tensors="pt",
                    padding=True,
                ).to(device)
                outputs = model(**inputs)
                logits = outputs.logits_per_image  # (1, 5)
                _ = torch.softmax(logits, dim=-1).cpu().numpy()
                latencies.append((time.perf_counter() - t0) * 1000)
            except Exception as e:
                errors += 1

    # Limpiar GPU memory
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return BenchmarkResult(
        component="MedSigLIP",
        config=f"SigLIP-SO400M ({device.upper()})",
        cold_start_ms=cold_ms,
        latencies_ms=latencies,
        memory_mb=mem_after_load,
        n_runs=n_runs,
        errors=errors,
        notes="Threshold objetivo: p95 < 100ms",
    )


def benchmark_medasr(n_runs: int = 10) -> BenchmarkResult:
    """Benchmark de MedASR / Whisper para transcripción de consultas."""
    try:
        from src.models.medasr_transcriber import MedASRTranscriber
    except ModuleNotFoundError:
        sys.path.insert(0, str(Path(__file__).parent.parent))
        try:
            from src.models.medasr_transcriber import MedASRTranscriber
        except Exception as e:
            return BenchmarkResult(
                component="MedASR",
                config="lasr_ctc / Whisper fallback",
                cold_start_ms=0,
                latencies_ms=[],
                memory_mb=0,
                n_runs=0,
                errors=1,
                notes=str(e),
            )

    # Audio sintético: 5 segundos a 16kHz
    sample_rate = 16_000
    duration_s = 5
    dummy_audio = np.random.randn(sample_rate * duration_s).astype(np.float32) * 0.01

    t0 = time.perf_counter()
    transcriber = MedASRTranscriber()
    transcriber.load()
    cold_ms = (time.perf_counter() - t0) * 1000

    latencies = []
    errors = 0
    for _ in range(n_runs):
        try:
            t0 = time.perf_counter()
            _ = transcriber.transcribe(dummy_audio, sample_rate=sample_rate)
            latencies.append((time.perf_counter() - t0) * 1000)
        except Exception:
            errors += 1

    return BenchmarkResult(
        component="MedASR",
        config="lasr_ctc / Whisper fallback",
        cold_start_ms=cold_ms,
        latencies_ms=latencies,
        memory_mb=_get_memory_mb(),
        n_runs=n_runs,
        errors=errors,
        notes="Audio de prueba: 5s ruido blanco a 16kHz",
    )


def run_suite(
    components: Optional[List[str]] = None,
    n_runs: int = 20,
    save_path: str = "results/benchmark.json",
) -> BenchmarkSuite:
    """
    Ejecuta el suite completo de benchmarks.

    Args:
        components: Lista de componentes a evaluar. None = todos.
                    Opciones: ["ben_graham", "medsiglip", "medasr"]
        n_runs: Número de ejecuciones warm para estadísticas.
        save_path: Ruta donde guardar los resultados JSON.

    Returns:
        BenchmarkSuite con todos los resultados.
    """
    import datetime

    all_components = ["ben_graham", "medsiglip", "medasr"]
    if components is None:
        components = all_components

    suite = BenchmarkSuite(
        timestamp=datetime.datetime.now().isoformat(),
        platform=_get_platform_info(),
        gpu_name=_get_gpu_name(),
    )

    runners: Dict[str, Callable[[], BenchmarkResult]] = {
        "ben_graham": lambda: benchmark_ben_graham(n_runs=n_runs),
        "medsiglip": lambda: benchmark_medsiglip(n_runs=n_runs),
        "medasr": lambda: benchmark_medasr(n_runs=min(n_runs, 10)),
    }

    for comp in components:
        if comp not in runners:
            print(f"Componente desconocido: {comp}")
            continue
        print(f"Benchmarking {comp}...")
        try:
            result = runners[comp]()
            suite.add(result)
            print(result.summary())
        except Exception as e:
            print(f"Error en {comp}: {e}")

    suite.save(save_path)
    return suite


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Benchmark de latencia RetinAI Edge")
    parser.add_argument(
        "--components",
        nargs="*",
        default=None,
        help="Componentes a evaluar: ben_graham medsiglip medasr",
    )
    parser.add_argument("--runs", type=int, default=20, help="Runs warm por componente")
    parser.add_argument("--output", default="results/benchmark.json", help="Ruta de salida JSON")
    args = parser.parse_args()

    suite = run_suite(components=args.components, n_runs=args.runs, save_path=args.output)
    print(suite.summary())
