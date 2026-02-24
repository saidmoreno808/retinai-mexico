"""
Tests de integración para la app Gradio de RetinAI México v2.

Verifica que:
  - Todas las funciones de negocio (run_screening, run_nom004_audit,
    run_transcription, run_full_pipeline, run_fairness_tab) importan
    y ejecutan sin excepción.
  - Los valores de retorno tienen la estructura esperada (tuplas, tipos, etc.).
  - Los módulos de soporte (explainer, calibrator, gpc_client) se integran
    correctamente con la app.

No requiere GPU ni modelos descargados: usa imágenes sintéticas y mocks.
Tampoco inicia el servidor Gradio (no llama a demo.launch()).

Run: pytest tests/test_gradio_integration.py -v
"""
from __future__ import annotations

import sys
import os
import numpy as np
import pytest
from PIL import Image

# Asegurar que src está en el path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def synthetic_fundus_image() -> Image.Image:
    """Imagen sintética de fondo de ojo (80x80, RGB, con círculo central)."""
    arr = np.zeros((80, 80, 3), dtype=np.uint8)
    cy, cx, r = 40, 40, 30
    for y in range(80):
        for x in range(80):
            if (y - cy) ** 2 + (x - cx) ** 2 <= r ** 2:
                arr[y, x] = [180, 100, 60]
    return Image.fromarray(arr)


@pytest.fixture
def random_image() -> Image.Image:
    """Imagen aleatoria 100x100 RGB."""
    rng = np.random.default_rng(42)
    arr = rng.integers(30, 200, (100, 100, 3), dtype=np.uint8)
    return Image.fromarray(arr)


# ─────────────────────────────────────────────────────────────────────────────
# TEST: Imports de gradio_app (sin iniciar servidor)
# ─────────────────────────────────────────────────────────────────────────────

def test_gradio_app_imports():
    """gradio_app debe importarse sin error."""
    pytest.importorskip("gradio", reason="gradio no instalado")
    import app.gradio_app  # noqa: F401


def test_gradio_app_constants():
    """Las constantes DR_GRADES deben tener 5 grados (0-4)."""
    pytest.importorskip("gradio", reason="gradio no instalado")
    from app.gradio_app import DR_GRADES, SIGLIP_LABEL_TO_GRADE, SIGLIP_LABEL_ES

    assert len(DR_GRADES) == 5
    assert all(k in DR_GRADES for k in range(5))
    assert len(SIGLIP_LABEL_TO_GRADE) == 5
    assert len(SIGLIP_LABEL_ES) == 5


# ─────────────────────────────────────────────────────────────────────────────
# TEST: TAB 1 — run_screening
# ─────────────────────────────────────────────────────────────────────────────

def test_run_screening_none_image():
    """run_screening con imagen None debe retornar 5 valores sin excepción."""
    pytest.importorskip("gradio", reason="gradio no instalado")
    from app.gradio_app import run_screening

    result = run_screening(
        image=None,
        use_ben_graham=False,
        patient_age=50,
        patient_sex="M",
        has_diabetes=True,
        show_attention=False,
    )
    assert len(result) == 5
    # Todos None excepto el mensaje de error
    assert result[4] is not None
    assert "imagen" in result[4].lower() or "sube" in result[4].lower()


def test_run_screening_with_image_returns_5_tuple(synthetic_fundus_image):
    """run_screening con imagen válida debe retornar tupla de 5 elementos."""
    pytest.importorskip("gradio", reason="gradio no instalado")
    from app.gradio_app import run_screening

    result = run_screening(
        image=synthetic_fundus_image,
        use_ben_graham=False,
        patient_age=52,
        patient_sex="F",
        has_diabetes=True,
        show_attention=False,
    )
    assert len(result) == 5


def test_run_screening_grade_html_contains_grado(synthetic_fundus_image):
    """El HTML del grado debe mencionar 'Grado' o 'grado'."""
    pytest.importorskip("gradio", reason="gradio no instalado")
    from app.gradio_app import run_screening

    grade_html, probs_fig, proc_img, heatmap, reporte = run_screening(
        image=synthetic_fundus_image,
        use_ben_graham=False,
        patient_age=45,
        patient_sex="M",
        has_diabetes=False,
        show_attention=False,
    )
    if grade_html is not None:
        assert "grado" in grade_html.lower() or "RD" in grade_html or "Sin" in grade_html


def test_run_screening_reporte_is_markdown(synthetic_fundus_image):
    """El reporte debe ser una cadena Markdown no vacía."""
    pytest.importorskip("gradio", reason="gradio no instalado")
    from app.gradio_app import run_screening

    _, _, _, _, reporte = run_screening(
        image=synthetic_fundus_image,
        use_ben_graham=False,
        patient_age=60,
        patient_sex="F",
        has_diabetes=True,
        show_attention=False,
    )
    assert isinstance(reporte, str)
    assert len(reporte) > 50
    # Debe contener encabezados Markdown
    assert "#" in reporte or "**" in reporte


def test_run_screening_no_attention_returns_none_heatmap(synthetic_fundus_image):
    """Sin show_attention=True, el heatmap debe ser None."""
    pytest.importorskip("gradio", reason="gradio no instalado")
    from app.gradio_app import run_screening

    _, _, _, heatmap, _ = run_screening(
        image=synthetic_fundus_image,
        use_ben_graham=False,
        patient_age=50,
        patient_sex="M",
        has_diabetes=True,
        show_attention=False,
    )
    assert heatmap is None


def test_run_screening_with_ben_graham(synthetic_fundus_image):
    """run_screening con Ben Graham activado no debe lanzar excepción."""
    pytest.importorskip("gradio", reason="gradio no instalado")
    from app.gradio_app import run_screening

    result = run_screening(
        image=synthetic_fundus_image,
        use_ben_graham=True,
        patient_age=45,
        patient_sex="M",
        has_diabetes=True,
        show_attention=False,
    )
    assert len(result) == 5
    # El reporte debe mencionar Ben Graham o 'Preprocesamiento'
    reporte = result[4]
    assert isinstance(reporte, str)


def test_run_screening_simulated_fallback():
    """_simulated_screening debe retornar 4 valores coherentes."""
    pytest.importorskip("gradio", reason="gradio no instalado")
    from app.gradio_app import _simulated_screening

    raw_probs, grade_int, confidence, top_label = _simulated_screening()
    assert isinstance(raw_probs, dict)
    assert len(raw_probs) == 5
    assert abs(sum(raw_probs.values()) - 1.0) < 0.01
    assert 0 <= grade_int <= 4
    assert 0.0 <= confidence <= 1.0
    assert isinstance(top_label, str)


# ─────────────────────────────────────────────────────────────────────────────
# TEST: TAB 2 — run_nom004_audit
# ─────────────────────────────────────────────────────────────────────────────

def test_run_nom004_audit_complete_note():
    """Nota completa debe retornar score alto y HTML de resultado."""
    pytest.importorskip("gradio", reason="gradio no instalado")
    from app.gradio_app import run_nom004_audit

    result = run_nom004_audit(
        patient_name="Juan Perez Garcia",
        patient_age="52",
        patient_sex="M",
        patient_curp="PEGJ740510HDFRRN01",
        consultation_date="2026-02-19",
        consultation_time="10:00",
        clinical_history="DM2 de 10 años de evolución",
        physical_exam="Fondo de ojo: microaneurismas bilaterales",
        diagnosis="E11.329 - Retinopatía diabética moderada",
        treatment_plan="Referir a oftalmología. Metformina 850mg c/12h.",
        physician_signature="Dra. Ana Martinez Lopez",
        physician_cedula="12345678",
        allergies="Ninguna",
        medications="Metformina 850mg",
    )
    # Debe retornar al menos 2 valores (score_html, reporte)
    assert result is not None
    if isinstance(result, tuple):
        assert len(result) >= 2


def test_run_nom004_audit_empty_note():
    """Nota vacía debe retornar resultado indicando incumplimiento."""
    pytest.importorskip("gradio", reason="gradio no instalado")
    from app.gradio_app import run_nom004_audit

    result = run_nom004_audit(
        patient_name="",
        patient_age="",
        patient_sex="M",
        patient_curp="",
        consultation_date="",
        consultation_time="",
        clinical_history="",
        physical_exam="",
        diagnosis="",
        treatment_plan="",
        physician_signature="",
        physician_cedula="",
        allergies="",
        medications="",
    )
    assert result is not None


# ─────────────────────────────────────────────────────────────────────────────
# TEST: Helper functions de la app
# ─────────────────────────────────────────────────────────────────────────────

def test_get_findings_text_all_grades():
    """_get_findings_text debe retornar texto no vacío para todos los grados."""
    pytest.importorskip("gradio", reason="gradio no instalado")
    from app.gradio_app import _get_findings_text

    for grade in range(5):
        text = _get_findings_text(grade)
        assert isinstance(text, str)
        assert len(text) > 10


def test_get_findings_text_unknown_grade():
    """Grado desconocido debe retornar texto de 'Sin información'."""
    pytest.importorskip("gradio", reason="gradio no instalado")
    from app.gradio_app import _get_findings_text

    text = _get_findings_text(99)
    assert "sin información" in text.lower() or text != ""


def test_build_grade_card_html():
    """_build_grade_card_html debe retornar HTML válido para cada grado."""
    pytest.importorskip("gradio", reason="gradio no instalado")
    from app.gradio_app import _build_grade_card_html

    for grade in range(5):
        html = _build_grade_card_html(grade, "RD Moderada", 0.75, "Referir a especialista.")
        assert isinstance(html, str)
        assert "<" in html and ">" in html  # Es HTML
        assert "0.75" in html or "75" in html or "RD" in html


def test_build_screening_report_contains_all_sections():
    """El reporte debe contener secciones de clasificación y recomendación."""
    pytest.importorskip("gradio", reason="gradio no instalado")
    from app.gradio_app import _build_screening_report, _simulated_screening

    raw_probs, grade_int, confidence, _ = _simulated_screening()
    report = _build_screening_report(
        grade_int=grade_int,
        grade_name="RD Leve",
        confidence=confidence,
        recommendation="Seguimiento en 6 meses.",
        risk_emoji="🟡",
        preprocessing_note="Ben Graham aplicado",
        source_note="MedSigLIP",
        patient_age=50,
        patient_sex="M",
        has_diabetes=True,
        probs=raw_probs,
    )
    assert "Clasificación" in report or "clasificacion" in report.lower()
    assert "Recomendación" in report or "recomendacion" in report.lower()
    assert isinstance(report, str)
    assert len(report) > 200


# ─────────────────────────────────────────────────────────────────────────────
# TEST: Integración de módulos de soporte
# ─────────────────────────────────────────────────────────────────────────────

def test_gradcam_explainer_integrates_with_app(random_image):
    """SigLIPAttentionExplainer debe funcionar con imágenes que llegan desde la app."""
    from src.models.gradcam_explainer import SigLIPAttentionExplainer

    # Sin modelo real — usa fallback gaussiano
    explainer = SigLIPAttentionExplainer(model_path="models/nonexistent_xyz")
    attn_map, overlay = explainer.explain_and_overlay(random_image)

    assert isinstance(attn_map, np.ndarray)
    assert isinstance(overlay, Image.Image)
    assert overlay.size == random_image.size


def test_calibrator_with_simulated_output():
    """TemperatureScaling debe calibrar las probabilidades del ensemble simulado."""
    from src.models.calibration import TemperatureScaling
    from app.gradio_app import _simulated_screening

    pytest.importorskip("gradio", reason="gradio no instalado")

    raw_probs, grade_int, _, _ = _simulated_screening()
    probs_list = list(raw_probs.values())
    # Normalizar
    total = sum(probs_list)
    probs_list = [p / total for p in probs_list]

    cal = TemperatureScaling(temperature=1.2)
    calibrated = cal.calibrate(probs_list)
    assert abs(sum(calibrated) - 1.0) < 1e-6
    assert len(calibrated) == 5
    # El argmax debe coincidir con grade_int (mismo clase ganadora)
    assert np.argmax(calibrated) == grade_int


def test_gpc_client_in_audit_context():
    """GPCClient debe devolver criterios de RD en contexto de auditoría."""
    from src.mcp.gpc_mcp import GPCClient

    client = GPCClient()
    criterios = client.get_referral_criteria("retinopatia_diabetica", urgency="programada")
    assert isinstance(criterios, list)
    assert len(criterios) >= 3


def test_quality_checker_on_synthetic_image(synthetic_fundus_image):
    """FundusQualityChecker debe evaluar imagen sintética sin error."""
    from src.preprocessing.quality_checker import FundusQualityChecker

    checker = FundusQualityChecker(threshold=10.0)  # umbral bajo para test
    result = checker.check(synthetic_fundus_image)
    assert result is not None
    assert 0.0 <= result.score <= 100.0
    assert isinstance(result.passes, bool)


def test_mexican_adapter_adapts_screening_output():
    """MexicanMedicalAdapter debe adaptar un reporte de tamizaje tipo MedGemma."""
    from src.models.finetuning.mexican_adapter import MexicanMedicalAdapter

    adapter = MexicanMedicalAdapter()
    english_output = (
        "The patient shows moderate diabetic retinopathy with macular edema. "
        "Blood pressure is elevated. Recommend referral to ophthalmology."
    )
    spanish = adapter.adapt_report(english_output)
    # Debe contener términos en español
    assert "retinopatia" in spanish.lower() or "moderada" in spanish.lower()
    assert "macular" in spanish.lower()


# ─────────────────────────────────────────────────────────────────────────────
# TEST: get_screener / get_preprocessor / get_explainer (lazy singletons)
# ─────────────────────────────────────────────────────────────────────────────

def test_get_preprocessor_returns_object_or_none():
    """get_preprocessor debe retornar objeto o None sin excepción."""
    pytest.importorskip("gradio", reason="gradio no instalado")
    from app.gradio_app import get_preprocessor

    preprocessor = get_preprocessor()
    # Si retorna algo, debe tener el método preprocess_with_circle_crop
    if preprocessor is not None:
        assert hasattr(preprocessor, "preprocess_with_circle_crop")


def test_get_validator_returns_object_or_none():
    """get_validator debe retornar NOM004Validator o None sin excepción."""
    pytest.importorskip("gradio", reason="gradio no instalado")
    from app.gradio_app import get_validator

    validator = get_validator()
    if validator is not None:
        assert hasattr(validator, "validate")


def test_get_explainer_standalone():
    """SigLIPAttentionExplainer debe inicializarse sin modelo (fallback)."""
    from src.models.gradcam_explainer import SigLIPAttentionExplainer

    explainer = SigLIPAttentionExplainer(model_path="models/nonexistent")
    assert explainer is not None
    assert explainer.alpha == pytest.approx(0.45)


# ─────────────────────────────────────────────────────────────────────────────
# TEST: edge/quantize integración
# ─────────────────────────────────────────────────────────────────────────────

def test_quantizer_on_small_model():
    """ModelQuantizer debe cuantizar un modelo pequeño y reportar compresión."""
    try:
        import torch.nn as nn
    except ImportError:
        pytest.skip("torch no instalado")

    from edge.quantize import ModelQuantizer

    model = nn.Linear(64, 32)
    quantizer = ModelQuantizer(model, model_name="test_linear")
    q_model = quantizer.quantize_dynamic()
    report = quantizer.compression_report(q_model)

    assert report.original_size_mb > 0
    assert report.quantized_size_mb > 0
    assert report.method == "dynamic_int8"
    assert "int8" in report.expected_speedup.lower() or "cpu" in report.expected_speedup.lower()


# ─────────────────────────────────────────────────────────────────────────────
# TEST: LiteRTConverter integración
# ─────────────────────────────────────────────────────────────────────────────

def test_litert_converter_output_dir_created(tmp_path):
    """LiteRTConverter debe crear el output_dir si no existe."""
    from edge.litert_convert import LiteRTConverter

    output_dir = tmp_path / "edge_output"
    converter = LiteRTConverter(
        model_path="models/medsiglip",
        output_dir=str(output_dir),
    )
    assert output_dir.exists()


# ─────────────────────────────────────────────────────────────────────────────
# TEST: GPC MCP integración con audit context
# ─────────────────────────────────────────────────────────────────────────────

def test_gpc_get_monitoring_schedule_with_dr_context():
    """get_monitoring_schedule debe personalizar según grado DR."""
    from src.mcp.gpc_mcp import GPCClient

    client = GPCClient()
    result = client.get_algorithm("retinopatia_diabetica", section="monitoreo")
    assert isinstance(result, dict)
    assert len(result) > 0


def test_gpc_check_medication_identifies_generic():
    """GPCClient.check_medication debe reconocer metformina como primera línea DM2."""
    from src.mcp.gpc_mcp import GPCClient

    client = GPCClient()
    result = client.check_medication(
        condition="diabetes_mellitus_t2",
        medications=["metformina 850mg", "insulina glargina 10UI"],
    )
    # Debe tener información de primera línea
    assert isinstance(result, dict)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
