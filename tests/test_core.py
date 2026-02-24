"""
Tests unitarios para RetinAI Mexico v2.

Cubre:
  - NOM-004 Validator
  - MedSigLIP Screener
  - MCP tools (FastMCP functions)
  - Clinical Graph (LangGraph)
  - FHIR generation
  - Ben Graham Preprocessor

Run with: pytest tests/test_core.py -v
"""
import pytest
from PIL import Image
import numpy as np


# ─────────────────────────────────────────────
# NOM-004 VALIDATOR
# ─────────────────────────────────────────────

def test_nom004_validator_complete():
    """Nota completa debe pasar con score 1.0."""
    from src.compliance.nom004_validator import NOM004Validator

    validator = NOM004Validator()

    complete_note = {
        "patient_name": "Juan Perez Garcia",
        "patient_age": 45,
        "patient_sex": "M",
        "consultation_date": "2026-02-18",
        "consultation_time": "10:30",
        "clinical_history": "Diabetes tipo 2 de 10 anos de evolucion",
        "physical_exam": "Fondo de ojo: microaneurismas bilaterales",
        "diagnosis": "E11.329 - Retinopatia diabetica moderada",
        "treatment_plan": "Referir a oftalmologia. Metformina 850mg c/12h.",
        "physician_signature": "Dr. Ana Martinez Lopez",
        "physician_cedula": "87654321",
    }

    result = validator.validate(complete_note)
    assert result.is_compliant, f"Nota completa debe pasar. Faltantes: {result.missing_elements}"
    assert result.score == 1.0
    assert len(result.missing_elements) == 0


def test_nom004_validator_incomplete():
    """Nota incompleta debe fallar con elementos faltantes."""
    from src.compliance.nom004_validator import NOM004Validator

    validator = NOM004Validator()

    incomplete_note = {
        "patient_name": "Test Patient",
        "diagnosis": "DR moderada",
    }

    result = validator.validate(incomplete_note)
    assert not result.is_compliant
    assert result.score < 1.0
    assert len(result.missing_elements) > 0
    # Campos criticos deben estar en faltantes
    assert "patient_age" in result.missing_elements
    assert "physician_cedula" in result.missing_elements


def test_nom004_validator_score_range():
    """Score debe estar entre 0 y 1."""
    from src.compliance.nom004_validator import NOM004Validator

    validator = NOM004Validator()
    result = validator.validate({})
    assert 0.0 <= result.score <= 1.0


def test_nom004_report_format():
    """El reporte debe ser texto no vacio."""
    from src.compliance.nom004_validator import NOM004Validator

    validator = NOM004Validator()
    result = validator.validate({"patient_name": "Test"})
    report = validator.format_report(result)
    assert isinstance(report, str)
    assert len(report) > 0
    assert "NOM-004" in report


# ─────────────────────────────────────────────
# MEDSIGLIP SCREENER
# ─────────────────────────────────────────────

@pytest.mark.slow
def test_medsiglip_screener():
    """Test MedSigLIP screener con imagen dummy.

    Marcado como slow — requiere ~4GB RAM para cargar el modelo.
    Ejecutar con: pytest -m slow
    Omitido por defecto en la suite rapida.
    """
    from src.models.medsiglip_screener import MedSigLIPScreener

    dummy_image = Image.fromarray(
        np.random.randint(0, 255, (384, 384, 3), dtype=np.uint8)
    )

    try:
        screener = MedSigLIPScreener(model_path="models/medsiglip")
    except OSError as e:
        if "paginaci" in str(e) or "page file" in str(e).lower() or "1455" in str(e):
            pytest.skip(f"Memoria insuficiente para cargar MedSigLIP (3.3 GB): {e}")
        raise

    # Test screen() retorna 5 clases con probabilidades validas
    probs = screener.screen(dummy_image)
    assert len(probs) == 5, f"Esperado 5 clases, obtenido {len(probs)}"
    assert all(0 <= p <= 1 for p in probs.values()), "Probabilidades deben estar en [0,1]"
    assert abs(sum(probs.values()) - 1.0) < 0.01, "Probabilidades deben sumar ~1.0"

    # Test predict_class() retorna label y confianza validos
    label, confidence = screener.predict_class(dummy_image)
    assert label in screener.DR_LABELS, f"Label '{label}' no esta en DR_LABELS"
    assert 0 <= confidence <= 1, f"Confianza {confidence} fuera de [0,1]"


def test_medsiglip_labels():
    """DR_LABELS debe tener exactamente 5 etiquetas ordenadas por severidad."""
    from src.models.medsiglip_screener import MedSigLIPScreener

    assert len(MedSigLIPScreener.DR_LABELS) == 5
    assert MedSigLIPScreener.DR_LABELS[0] == "no diabetic retinopathy"
    assert MedSigLIPScreener.DR_LABELS[4] == "proliferative diabetic retinopathy"


# ─────────────────────────────────────────────
# MCP TOOLS (FastMCP functions)
# ─────────────────────────────────────────────

def test_mcp_check_nom004():
    """check_nom004_compliance debe retornar score y missing_elements."""
    from src.mcp.clinical_audit_mcp import check_nom004_compliance

    result = check_nom004_compliance(clinical_note={
        "patient_name": "Test",
        "diagnosis": "DR",
    })

    assert "is_compliant" in result
    assert "score" in result
    assert "missing_elements" in result
    assert isinstance(result["is_compliant"], bool)
    assert 0.0 <= result["score"] <= 1.0
    assert isinstance(result["missing_elements"], list)


def test_mcp_check_nom004_complete():
    """Nota completa debe ser compliant."""
    from src.mcp.clinical_audit_mcp import check_nom004_compliance

    result = check_nom004_compliance(clinical_note={
        "patient_name": "Juan Perez",
        "patient_age": "50",
        "patient_sex": "M",
        "consultation_date": "2026-02-18",
        "consultation_time": "10:00",
        "clinical_history": "DM2",
        "physical_exam": "Fondo de ojo normal",
        "diagnosis": "E11.9",
        "treatment_plan": "Metformina 850mg",
        "physician_signature": "Dr. Test",
        "physician_cedula": "12345678",
    })

    assert result["is_compliant"] is True
    assert result["score"] == 1.0


def test_mcp_gpc_retinopatia():
    """GPC para retinopatia diabetica debe retornar recomendaciones."""
    from src.mcp.clinical_audit_mcp import get_gpc_recommendation

    result = get_gpc_recommendation(
        condition="retinopatia_diabetica",
        dr_grade=2,
        age=50,
    )

    assert "gpc_code" in result
    assert result["gpc_code"] == "GPC-IMSS-171-09"
    assert "treatment_recommendation" in result
    assert "urgency" in result
    assert result["urgency"] == "amarillo"  # Grado 2 = amarillo


def test_mcp_gpc_urgency_levels():
    """Urgencia debe seguir la escala correcta por grado ICDR."""
    from src.mcp.clinical_audit_mcp import get_gpc_recommendation

    assert get_gpc_recommendation("retinopatia_diabetica", dr_grade=0)["urgency"] == "verde"
    assert get_gpc_recommendation("retinopatia_diabetica", dr_grade=1)["urgency"] == "verde"
    assert get_gpc_recommendation("retinopatia_diabetica", dr_grade=2)["urgency"] == "amarillo"
    assert get_gpc_recommendation("retinopatia_diabetica", dr_grade=3)["urgency"] == "rojo"
    assert get_gpc_recommendation("retinopatia_diabetica", dr_grade=4)["urgency"] == "rojo"


def test_mcp_gpc_unknown_condition():
    """Condicion desconocida debe retornar error con sugerencia."""
    from src.mcp.clinical_audit_mcp import get_gpc_recommendation

    result = get_gpc_recommendation(condition="malaria")
    assert "error" in result
    assert "available_conditions" in result


def test_mcp_fhir_observation():
    """generate_fhir_resource debe retornar Observation valido."""
    from src.mcp.clinical_audit_mcp import generate_fhir_resource

    result = generate_fhir_resource(
        resource_type="Observation",
        patient_name="Juan Perez",
        patient_id="PT-001",
        dr_grade=2,
        dr_confidence=0.85,
        triage_level="amarillo",
    )

    assert result["success"] is True
    assert result["fhir_version"] == "R4"
    resource = result["resource"]
    assert resource["resourceType"] == "Observation"
    assert resource["status"] == "final"


def test_mcp_fhir_bundle():
    """Bundle FHIR debe contener Patient + Observation + ServiceRequest."""
    from src.mcp.clinical_audit_mcp import generate_fhir_resource

    result = generate_fhir_resource(
        resource_type="Bundle",
        patient_name="Test",
        patient_id="PT-999",
        curp="PEGJ720101HDFRRN09",
        dr_grade=3,
        triage_level="rojo",
        requires_referral=True,
    )

    assert result["success"] is True
    bundle = result["resource"]
    assert bundle["resourceType"] == "Bundle"
    resource_types = [e["resource"]["resourceType"] for e in bundle["entry"]]
    assert "Patient" in resource_types
    assert "Observation" in resource_types
    assert "ServiceRequest" in resource_types


def test_mcp_fhir_invalid_type():
    """resource_type invalido debe retornar error descriptivo."""
    from src.mcp.clinical_audit_mcp import generate_fhir_resource

    result = generate_fhir_resource(
        resource_type="InvalidType",
        patient_name="Test",
        patient_id="PT-000",
    )
    assert "error" in result
    assert "supported_types" in result


def test_mcp_validate_prescription_safe():
    """Prescripcion segura no debe tener alertas criticas."""
    from src.mcp.clinical_audit_mcp import validate_prescription

    result = validate_prescription(
        medications=["Metformina 850mg c/12h", "Enalapril 10mg c/24h"],
        age=50,
        weight_kg=75.0,
        tfg=80.0,
    )

    assert result["is_safe"] is True
    assert len(result["critical_alerts"]) == 0


def test_mcp_validate_prescription_metformina_tfg():
    """Metformina con TFG < 30 debe generar alerta critica."""
    from src.mcp.clinical_audit_mcp import validate_prescription

    result = validate_prescription(
        medications=["Metformina 850mg c/12h"],
        age=60,
        tfg=25.0,
    )

    assert result["is_safe"] is False
    assert len(result["critical_alerts"]) > 0
    assert any("Metformina" in a["medication"] for a in result["critical_alerts"])


def test_mcp_validate_prescription_generic_violation():
    """Medicamento de marca debe detectar violacion de genericos."""
    from src.mcp.clinical_audit_mcp import validate_prescription

    result = validate_prescription(
        medications=["Glucophage 850mg c/12h"],  # Marca en lugar de Metformina
        age=45,
    )

    assert result["generic_compliance"]["is_compliant"] is False
    assert len(result["generic_compliance"]["violations"]) > 0


# ─────────────────────────────────────────────
# CLINICAL GRAPH (LangGraph)
# ─────────────────────────────────────────────

def test_clinical_graph_validate_patient_ok():
    """Paciente con campos obligatorios debe pasar validacion."""
    from src.agents.clinical_graph import validate_patient

    state = {
        "patient_name": "Juan Perez",
        "age": 52,
        "sex": "M",
        "curp": "PEGJ720101HDFRRN09",
        "revision_count": 0,
        "requires_referral": False,
        "audit_passed": False,
        "messages": [],
    }

    result = validate_patient(state)
    assert result["next_step"] == "analyze_images"
    assert "error_message" not in result or not result.get("error_message")


def test_clinical_graph_validate_patient_missing():
    """Paciente sin campos obligatorios debe fallar."""
    from src.agents.clinical_graph import validate_patient

    state = {
        "age": 52,
        # Falta patient_name y sex
        "revision_count": 0,
        "requires_referral": False,
        "audit_passed": False,
        "messages": [],
    }

    result = validate_patient(state)
    assert result["next_step"] == "end_error"
    assert result.get("error_message")


def test_clinical_graph_triage_levels():
    """Triaje debe asignar nivel correcto segun grado DR."""
    from src.agents.clinical_graph import triage

    base_state = {
        "patient_name": "Test",
        "age": 50,
        "sex": "M",
        "revision_count": 0,
        "requires_referral": False,
        "audit_passed": False,
        "messages": [],
    }

    for grade, expected_level, expected_referral in [
        (0, "verde", False),
        (1, "verde", False),
        (2, "amarillo", True),
        (3, "rojo", True),
        (4, "rojo", True),
    ]:
        state = {**base_state, "dr_grade": grade}
        result = triage(state)
        assert result["triage_level"] == expected_level, \
            f"Grado {grade}: esperado {expected_level}, obtenido {result['triage_level']}"
        assert result["requires_referral"] == expected_referral, \
            f"Grado {grade}: requires_referral esperado {expected_referral}"


def test_clinical_graph_audit_passes():
    """Nota completa debe pasar la auditoria NOM-004."""
    from src.agents.clinical_graph import audit_note

    state = {
        "patient_name": "Test",
        "age": 50,
        "sex": "M",
        "revision_count": 0,
        "requires_referral": False,
        "audit_passed": False,
        "messages": [],
        "structured_note": {
            "patient_name": "Juan Perez",
            "patient_age": "50",
            "patient_sex": "M",
            "consultation_date": "2026-02-18",
            "consultation_time": "10:00",
            "clinical_history": "DM2 de 10 anos",
            "physical_exam": "Fondo de ojo normal",
            "diagnosis": "E11.9",
            "treatment_plan": "Metformina 850mg c/12h",
            "physician_signature": "Dr. Test",
            "physician_cedula": "12345678",
        },
    }

    result = audit_note(state)
    assert result["audit_score"] == 1.0
    assert result["audit_passed"] is True


def test_clinical_graph_curp_validation():
    """CURP invalido debe ser detectado."""
    from src.agents.clinical_graph import _validate_curp

    assert _validate_curp("PEGJ720101HDFRRN09") is True
    assert _validate_curp("INVALID") is False
    assert _validate_curp("") is False
    assert _validate_curp(None) is False


def test_clinical_graph_full_flow_no_image():
    """Pipeline completo sin imagen debe ejecutarse sin errores."""
    from src.agents.clinical_graph import create_clinical_graph, create_initial_state

    graph = create_clinical_graph()

    initial = create_initial_state(
        patient_name="Juan Perez Garcia",
        age=52,
        sex="M",
        curp="PEGJ720101HDFRRN09",
        fundus_image_path=None,
        medical_history="DM2 de 10 anos. HTA controlada.",
    )

    result = graph.invoke(initial)

    # El grafo debe completar sin excepcion
    assert result is not None
    # Debe haber mensajes del pipeline
    assert len(result.get("messages", [])) > 0
    # El triaje debe haberse ejecutado (sin imagen, grado None)
    assert result.get("triage_level") in ("verde", "amarillo", "rojo")
    # El score de auditoria debe ser float
    assert isinstance(result.get("audit_score"), float)


# ─────────────────────────────────────────────
# BEN GRAHAM PREPROCESSOR
# ─────────────────────────────────────────────

def test_ben_graham_output_size():
    """Preprocesamiento debe preservar el tamano original."""
    from src.preprocessing.ben_graham import BenGrahamPreprocessor

    preprocessor = BenGrahamPreprocessor()
    dummy = Image.fromarray(np.random.randint(50, 200, (512, 512, 3), dtype=np.uint8))

    processed = preprocessor.preprocess(dummy)
    assert processed.size == dummy.size


def test_ben_graham_pixel_range():
    """Imagen procesada debe tener pixeles en [0, 255]."""
    from src.preprocessing.ben_graham import BenGrahamPreprocessor

    preprocessor = BenGrahamPreprocessor()
    dummy = Image.fromarray(np.random.randint(50, 200, (256, 256, 3), dtype=np.uint8))

    processed = preprocessor.preprocess(dummy)
    arr = np.array(processed)
    assert arr.min() >= 0
    assert arr.max() <= 255


def test_ben_graham_circle_crop():
    """preprocess_with_circle_crop no debe lanzar excepcion."""
    from src.preprocessing.ben_graham import BenGrahamPreprocessor

    preprocessor = BenGrahamPreprocessor()
    dummy = Image.fromarray(np.random.randint(50, 200, (512, 512, 3), dtype=np.uint8))

    processed = preprocessor.preprocess_with_circle_crop(dummy)
    assert processed is not None
    arr = np.array(processed)
    assert arr.ndim == 3


# ─────────────────────────────────────────────
# FHIR GENERATOR
# ─────────────────────────────────────────────

def test_fhir_generator_patient():
    """Patient resource debe tener id, identifier y name."""
    from src.compliance.fhir_generator import FHIRGenerator
    gen = FHIRGenerator()
    patient = gen.build_patient("PAT-001", "GOMC800101HDFLNR09", "Maria Gonzalez")
    assert patient["resourceType"] == "Patient"
    assert patient["id"] == "PAT-001"
    assert patient["identifier"][0]["value"] == "GOMC800101HDFLNR09"
    assert patient["name"][0]["text"] == "Maria Gonzalez"


def test_fhir_generator_dr_observation():
    """Observation DR debe incluir grado ICDR en components."""
    from src.compliance.fhir_generator import FHIRGenerator
    gen = FHIRGenerator()
    obs = gen.build_dr_observation("PAT-001", dr_grade=2, confidence=0.87, triage_level="amarillo")
    assert obs["resourceType"] == "Observation"
    assert obs["status"] == "final"
    components = {c["code"]["text"]: c for c in obs["component"]}
    assert components["DR Grade ICDR"]["valueInteger"] == 2
    assert components["Model Confidence"]["valueQuantity"]["value"] == pytest.approx(0.87, abs=1e-4)


def test_fhir_generator_vital_signs():
    """Debe generarse una Observation por cada signo vital presente."""
    from src.compliance.fhir_generator import FHIRGenerator
    gen = FHIRGenerator()
    vitals = {"ta_sistolica": 130, "fc": 78, "peso": 70.0}
    obs_list = gen.build_vital_signs_observations("PAT-001", vitals)
    assert len(obs_list) == 3
    resource_types = {o["resourceType"] for o in obs_list}
    assert resource_types == {"Observation"}
    loinc_codes = {o["code"]["coding"][0]["code"] for o in obs_list}
    assert "8480-6" in loinc_codes   # ta_sistolica
    assert "8867-4" in loinc_codes   # fc
    assert "29463-7" in loinc_codes  # peso


def test_fhir_generator_service_request_priority():
    """Prioridad debe mapearse correctamente segun nivel de triaje."""
    from src.compliance.fhir_generator import FHIRGenerator
    gen = FHIRGenerator()
    sr_verde    = gen.build_referral_service_request("PAT-001", "verde")
    sr_amarillo = gen.build_referral_service_request("PAT-001", "amarillo")
    sr_rojo     = gen.build_referral_service_request("PAT-001", "rojo")
    assert sr_verde["priority"]    == "routine"
    assert sr_amarillo["priority"] == "urgent"
    assert sr_rojo["priority"]     == "stat"


def test_fhir_generator_complete_bundle():
    """Bundle completo debe incluir Patient, Encounter, Observation y DiagnosticReport."""
    from src.compliance.fhir_generator import FHIRGenerator
    gen = FHIRGenerator()
    state = {
        "patient_id":    "PAT-T01",
        "curp":          "PEGJ720101HDFRRN09",
        "patient_name":  "Juan Perez Garcia",
        "age":           52,
        "sex":           "M",
        "dr_grade":      2,
        "dr_confidence": 0.88,
        "triage_level":  "amarillo",
        "requires_referral": True,
        "vital_signs":   {"ta_sistolica": 130, "fc": 80},
    }
    bundle = gen.build_complete_bundle(state)
    assert bundle["resourceType"] == "Bundle"
    resource_types = [e["resource"]["resourceType"] for e in bundle["entry"]]
    assert "Patient"         in resource_types
    assert "Encounter"       in resource_types
    assert "Observation"     in resource_types
    assert "DiagnosticReport" in resource_types
    assert "ServiceRequest"  in resource_types


def test_fhir_generator_validate_bundle():
    """Bundle valido no debe tener errores de validacion estructural."""
    from src.compliance.fhir_generator import FHIRGenerator
    gen = FHIRGenerator()
    bundle = gen.build_complete_bundle({
        "patient_id": "TEST", "patient_name": "Test",
        "dr_grade": 0, "requires_referral": False,
    })
    result = gen.validate_bundle(bundle)
    assert result["valid"] is True
    assert result["errors"] == []


# ─────────────────────────────────────────────
# CLINICAL METRICS
# ─────────────────────────────────────────────

def test_metrics_qwk_perfect():
    """QWK debe ser 1.0 cuando predicciones = verdad."""
    from src.evaluation.metrics import ClinicalMetrics
    m = ClinicalMetrics()
    y = [0, 1, 2, 3, 4, 0, 2, 4]
    assert m.quadratic_weighted_kappa(y, y) == pytest.approx(1.0)


def test_metrics_qwk_range():
    """QWK debe estar en [-1, 1] para predicciones arbitrarias."""
    from src.evaluation.metrics import ClinicalMetrics
    rng = np.random.default_rng(0)
    y_true = rng.integers(0, 5, 200).tolist()
    y_pred = rng.integers(0, 5, 200).tolist()
    m = ClinicalMetrics()
    qwk = m.quadratic_weighted_kappa(y_true, y_pred)
    assert -1.0 <= qwk <= 1.0


def test_metrics_sensitivity_grade3_zero():
    """Si grado 3 siempre se predice como 2, sensibilidad grado 3 = 0."""
    from src.evaluation.metrics import ClinicalMetrics
    m = ClinicalMetrics()
    y_true = [3, 3, 3, 0, 1, 2, 4]
    y_pred = [2, 2, 2, 0, 1, 2, 4]   # grado 3 siempre predicho como 2
    result = m.compute_all(y_true, y_pred)
    grade3 = next(pc for pc in result.per_class if pc.grade == 3)
    assert grade3.sensitivity == pytest.approx(0.0)


def test_metrics_compute_all_returns_result():
    """compute_all debe devolver ClinicalEvaluationResult con todos los campos."""
    from src.evaluation.metrics import ClinicalMetrics, ClinicalEvaluationResult
    m = ClinicalMetrics()
    y = [0, 1, 2, 3, 4] * 20
    result = m.compute_all(y, y)
    assert isinstance(result, ClinicalEvaluationResult)
    assert result.qwk == pytest.approx(1.0)
    assert result.accuracy == pytest.approx(1.0)
    assert len(result.per_class) == 5
    assert result.confusion_matrix is not None


def test_metrics_adjacent_error_rate():
    """Errores de grado 3 predichos como 2 deben ser 100% adyacentes."""
    from src.evaluation.metrics import ClinicalMetrics
    m = ClinicalMetrics()
    y_true = [3, 3, 3]
    y_pred = [2, 2, 2]
    result = m.compute_all(y_true, y_pred)
    assert result.adjacent_error_rate == pytest.approx(1.0)


# ─────────────────────────────────────────────
# FAIRNESS ANALYZER
# ─────────────────────────────────────────────

def test_fairness_synthetic_runs():
    """analyze_synthetic debe devolver FullFairnessReport sin excepciones."""
    from src.evaluation.fairness_mexico import FairnessAnalyzer, FullFairnessReport
    analyzer = FairnessAnalyzer()
    report = analyzer.analyze_synthetic(n_samples=200, seed=42, inject_bias=False)
    assert isinstance(report, FullFairnessReport)
    assert len(report.dimension_results) == 5  # 5 dimensiones demograficas


def test_fairness_dimensions_present():
    """Todas las dimensiones demograficas deben estar en el reporte."""
    from src.evaluation.fairness_mexico import FairnessAnalyzer
    analyzer = FairnessAnalyzer()
    report = analyzer.analyze_synthetic(n_samples=500, seed=0)
    dims = {fr.dimension for fr in report.dimension_results}
    assert "geography"    in dims
    assert "urbanization" in dims
    assert "indigenous"   in dims
    assert "sex"          in dims
    assert "literacy"     in dims


def test_fairness_bias_detected():
    """Con inject_bias=True, alguna dimension debe tener alerta warning o critical."""
    from src.evaluation.fairness_mexico import FairnessAnalyzer
    analyzer = FairnessAnalyzer()
    report = analyzer.analyze_synthetic(n_samples=1000, seed=42, inject_bias=True)
    alerts = {fr.alert_level for fr in report.dimension_results}
    assert "warning" in alerts or "critical" in alerts


def test_fairness_to_dict_serializable():
    """to_dict debe devolver un dict serializable a JSON."""
    import json
    from src.evaluation.fairness_mexico import FairnessAnalyzer
    analyzer = FairnessAnalyzer()
    report = analyzer.analyze_synthetic(n_samples=200, seed=1)
    d = analyzer.to_dict(report)
    json_str = json.dumps(d)
    assert len(json_str) > 100


# ─────────────────────────────────────────────
# VALIDATE REFERRAL NODE
# ─────────────────────────────────────────────

def _base_referral_state(**kwargs):
    """Estado base para tests de validate_referral."""
    base = {
        "patient_name": "Juan Perez",
        "age": 52,
        "sex": "M",
        "revision_count": 0,
        "requires_referral": False,
        "audit_passed": True,
        "messages": [],
    }
    base.update(kwargs)
    return base


def test_validate_referral_always_continues():
    """validate_referral nunca bloquea — siempre emite next_step=generate_referral."""
    from src.agents.clinical_graph import validate_referral

    state = _base_referral_state(dr_grade=2, triage_level="amarillo")
    result = validate_referral(state)
    assert result["next_step"] == "generate_referral"


def test_validate_referral_invalid_curp_warning():
    """CURP inválido debe registrar advertencia pero continuar."""
    from src.agents.clinical_graph import validate_referral

    state = _base_referral_state(
        curp="INVALID",
        dr_grade=0,
        triage_level="verde",
    )
    result = validate_referral(state)
    assert result["next_step"] == "generate_referral"
    # Mensaje de auditoría debe mencionar la advertencia
    last_msg = result["messages"][-1].content
    assert "advertencia" in last_msg.lower() or "correc" in last_msg.lower()


def test_validate_referral_triage_forces_referral():
    """Triaje amarillo con requires_referral=False debe corregirse a True."""
    from src.agents.clinical_graph import validate_referral

    state = _base_referral_state(
        dr_grade=2,
        triage_level="amarillo",
        requires_referral=False,
    )
    result = validate_referral(state)
    assert result["requires_referral"] is True


def test_validate_referral_rojo_forces_referral():
    """Triaje rojo siempre requiere referencia."""
    from src.agents.clinical_graph import validate_referral

    state = _base_referral_state(
        dr_grade=4,
        triage_level="rojo",
        requires_referral=False,
    )
    result = validate_referral(state)
    assert result["requires_referral"] is True


def test_validate_referral_fills_patient_id():
    """Si falta patient_id, debe generarse automáticamente."""
    from src.agents.clinical_graph import validate_referral

    state = _base_referral_state(dr_grade=1, triage_level="verde")
    state.pop("patient_id", None)
    result = validate_referral(state)
    assert result.get("patient_id")
    assert result["patient_id"].startswith("PT-")


def test_validate_referral_cie10_corrects_for_dr_grade():
    """CIE-10 incorrecto para el grado DR debe corregirse al canónico."""
    from src.agents.clinical_graph import validate_referral

    # Grado 2 → E11.329; si ponemos E11.9 (DM2 sin complicaciones), debe corregir
    state = _base_referral_state(
        dr_grade=2,
        diagnosis_cie10="E11.9",
        triage_level="amarillo",
    )
    result = validate_referral(state)
    # El código canónico para grado 2 es E11.329
    assert "E11.329" in result.get("diagnosis_cie10", "")


def test_validate_referral_infers_triage_from_grade():
    """Si falta triage_level, debe inferirse del grado DR."""
    from src.agents.clinical_graph import validate_referral

    state = _base_referral_state(dr_grade=3)
    state.pop("triage_level", None)
    result = validate_referral(state)
    assert result.get("triage_level") == "rojo"


def test_validate_referral_fills_triage_recommendation():
    """triage_recommendation debe llenarse si falta."""
    from src.agents.clinical_graph import validate_referral

    state = _base_referral_state(
        dr_grade=2,
        triage_level="amarillo",
    )
    state.pop("triage_recommendation", None)
    result = validate_referral(state)
    assert result.get("triage_recommendation")
    assert len(result["triage_recommendation"]) > 5


# ─────────────────────────────────────────────
# VALIDATE CIE-10 CODE (MCP tool)
# ─────────────────────────────────────────────

def test_validate_cie10_valid_code():
    """Código DR moderada debe ser válido en el catálogo."""
    from src.mcp.clinical_audit_mcp import validate_cie10_code

    result = validate_cie10_code(code="E11.329")
    assert result["valid"] is True
    assert result["code"] == "E11.329"
    assert "moderada" in result["description"].lower()


def test_validate_cie10_invalid_code():
    """Código inexistente debe retornar valid=False con mensaje."""
    from src.mcp.clinical_audit_mcp import validate_cie10_code

    result = validate_cie10_code(code="X99.999")
    assert result["valid"] is False
    assert "message" in result


def test_validate_cie10_code_with_description():
    """Código en formato 'E11.329 - Descripción' debe normalizar correctamente."""
    from src.mcp.clinical_audit_mcp import validate_cie10_code

    result = validate_cie10_code(code="E11.329 - RD moderada sin edema")
    assert result["valid"] is True
    assert result["code"] == "E11.329"


def test_validate_cie10_dr_grade_coherent():
    """Código canónico para grado 2 (E11.329) debe ser coherente."""
    from src.mcp.clinical_audit_mcp import validate_cie10_code

    result = validate_cie10_code(code="E11.329", dr_grade=2)
    assert result["coherent_with_dr_grade"] is True
    assert result["canonical_code_for_dr_grade"] == "E11.329"


def test_validate_cie10_dr_grade_incoherent():
    """DM2 sin complicaciones (E11.9) es incoherente con grado DR 3 severa."""
    from src.mcp.clinical_audit_mcp import validate_cie10_code

    result = validate_cie10_code(code="E11.9", dr_grade=3)
    assert result["coherent_with_dr_grade"] is False
    assert "coherence_warning" in result
    assert result["canonical_code_for_dr_grade"] == "E11.339"


def test_validate_cie10_suggestions_by_condition():
    """Buscar 'renal' debe retornar códigos N18.* (sin problemas de acento)."""
    from src.mcp.clinical_audit_mcp import validate_cie10_code

    result = validate_cie10_code(code="N18.3", suggest_for_condition="renal")
    assert "suggestions" in result
    codes = [s["code"] for s in result["suggestions"]]
    assert any(c.startswith("N18") for c in codes)


def test_validate_cie10_catalog_size():
    """El catálogo debe tener al menos 20 códigos."""
    from src.mcp.clinical_audit_mcp import validate_cie10_code

    result = validate_cie10_code(code="E11.9")
    assert result["catalog_size"] >= 20


def test_validate_cie10_all_dr_grades_canonical():
    """Los 5 códigos canónicos de grados DR deben ser válidos en el catálogo."""
    from src.mcp.clinical_audit_mcp import validate_cie10_code

    canonical = {0: "Z13.5", 1: "E11.319", 2: "E11.329", 3: "E11.339", 4: "E11.359"}
    for grade, code in canonical.items():
        result = validate_cie10_code(code=code, dr_grade=grade)
        assert result["valid"] is True, f"Grado {grade}: código {code} inválido"
        assert result["coherent_with_dr_grade"] is True, f"Grado {grade}: {code} incoherente"


# ─────────────────────────────────────────────
# DR ENSEMBLE
# ─────────────────────────────────────────────

def test_dr_ensemble_weight_validation():
    """Pesos que no suman 1.0 deben lanzar ValueError."""
    from src.models.dr_ensemble import DREnsemble

    with pytest.raises(ValueError, match="sumar 1.0"):
        DREnsemble(weight_siglip=0.3, weight_gemma=0.3)


def test_dr_ensemble_normalize_probs_valid():
    """_normalize_probs debe normalizar a suma=1.0."""
    from src.models.dr_ensemble import DREnsemble

    probs = DREnsemble._normalize_probs([2.0, 2.0, 2.0, 2.0, 2.0])
    assert abs(sum(probs) - 1.0) < 1e-6
    assert all(abs(p - 0.2) < 1e-6 for p in probs)


def test_dr_ensemble_normalize_probs_zero():
    """_normalize_probs con todos ceros debe retornar distribución uniforme."""
    from src.models.dr_ensemble import DREnsemble

    probs = DREnsemble._normalize_probs([0.0, 0.0, 0.0, 0.0, 0.0])
    assert abs(sum(probs) - 1.0) < 1e-6
    assert all(abs(p - 0.2) < 1e-6 for p in probs)


def test_dr_ensemble_gemma_unavailable_siglip_only():
    """Si gemma_path no existe, is_ensemble_active() debe ser False (SIGLIP_ONLY)."""
    from src.models.dr_ensemble import DREnsemble

    ensemble = DREnsemble(
        siglip_path="models/medsiglip",
        gemma_path="models/nonexistent_path_xyz",
    )
    assert ensemble.is_ensemble_active() is False


def test_dr_ensemble_resolve_device_auto():
    """_resolve_device('auto') debe retornar 'cuda' o 'cpu' sin excepción."""
    from src.models.dr_ensemble import DREnsemble

    device = DREnsemble._resolve_device("auto")
    assert device in ("cuda", "cpu")


def test_dr_ensemble_resolve_device_explicit():
    """_resolve_device con valor explícito debe retornarlo tal cual."""
    from src.models.dr_ensemble import DREnsemble

    assert DREnsemble._resolve_device("cpu") == "cpu"


def test_dr_ensemble_result_dataclass():
    """EnsembleResult debe construirse correctamente con todos sus campos."""
    from src.models.dr_ensemble import EnsembleResult

    result = EnsembleResult(
        grade=2,
        grade_name="Retinopatía diabética moderada",
        confidence=0.75,
        probabilities={"no diabetic retinopathy": 0.05},
        probabilities_es={"Retinopatía diabética moderada": 0.75},
        mode="SIGLIP_ONLY",
        siglip_grade=2,
        gemma_grade=None,
        weights_used=(1.0, 0.0),
    )
    assert result.grade == 2
    assert result.mode == "SIGLIP_ONLY"
    assert result.gemma_grade is None


# ─────────────────────────────────────────────
# GRADCAM EXPLAINER
# ─────────────────────────────────────────────

def test_gradcam_gaussian_fallback_shape():
    """Heatmap gaussiano debe tener shape (grid_size, grid_size) y rango [0,1]."""
    from src.models.gradcam_explainer import SigLIPAttentionExplainer

    heatmap = SigLIPAttentionExplainer._gaussian_center_heatmap(grid_size=27)
    assert heatmap.shape == (27, 27)
    assert heatmap.min() >= 0.0
    assert heatmap.max() <= 1.0
    assert heatmap.max() == pytest.approx(1.0)


def test_gradcam_gaussian_center_peak():
    """El valor máximo del gaussiano debe estar en la región central."""
    from src.models.gradcam_explainer import SigLIPAttentionExplainer

    heatmap = SigLIPAttentionExplainer._gaussian_center_heatmap(grid_size=10)
    max_idx = np.unravel_index(np.argmax(heatmap), heatmap.shape)
    cy, cx = heatmap.shape[0] // 2, heatmap.shape[1] // 2
    # El máximo debe estar dentro de ±2 píxeles del centro
    assert abs(max_idx[0] - cy) <= 2
    assert abs(max_idx[1] - cx) <= 2


def test_gradcam_resize_array():
    """_resize_array debe cambiar dimensiones manteniendo rango [0,1]."""
    from src.models.gradcam_explainer import SigLIPAttentionExplainer

    arr = np.random.rand(27, 27).astype(np.float32)
    arr /= arr.max()
    resized = SigLIPAttentionExplainer._resize_array(arr, target_h=100, target_w=100)
    assert resized.shape == (100, 100)
    assert resized.min() >= 0.0
    assert resized.max() <= 1.0


def test_gradcam_jet_colormap_shape():
    """_jet_colormap debe retornar array (H, W, 3) uint8."""
    from src.models.gradcam_explainer import _jet_colormap

    arr = np.linspace(0, 1, 100).reshape(10, 10).astype(np.float32)
    rgb = _jet_colormap(arr)
    assert rgb.shape == (10, 10, 3)
    assert rgb.dtype == np.uint8
    assert rgb.min() >= 0
    assert rgb.max() <= 255


def test_gradcam_hot_colormap_zero_to_one():
    """_hot_colormap: valor 0 debe ser negro y valor 1 debe ser blanco."""
    from src.models.gradcam_explainer import _hot_colormap

    zeros = np.zeros((1, 1), dtype=np.float32)
    ones = np.ones((1, 1), dtype=np.float32)
    black = _hot_colormap(zeros)
    white = _hot_colormap(ones)
    assert black[0, 0].tolist() == [0, 0, 0]
    assert white[0, 0].tolist() == [255, 255, 255]


def test_gradcam_overlay_returns_pil_image():
    """overlay() debe retornar PIL Image RGB del mismo tamaño que la entrada."""
    from src.models.gradcam_explainer import SigLIPAttentionExplainer

    explainer = SigLIPAttentionExplainer(alpha=0.5)
    img = Image.fromarray(np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8))
    attn_map = np.random.rand(27, 27).astype(np.float32)
    attn_map /= attn_map.max()

    result = explainer.overlay(img, attention_map=attn_map)
    assert isinstance(result, Image.Image)
    assert result.size == (100, 100)
    assert result.mode == "RGB"


def test_gradcam_explain_and_overlay_fallback():
    """Sin modelo real, explain() debe usar fallback gaussiano sin error."""
    from src.models.gradcam_explainer import SigLIPAttentionExplainer

    # Explainer sin modelo — forzará fallback gaussiano
    explainer = SigLIPAttentionExplainer(model_path="nonexistent_path_xyz")
    img = Image.fromarray(np.ones((80, 80, 3), dtype=np.uint8) * 128)

    attn_map, overlay = explainer.explain_and_overlay(img)
    assert isinstance(attn_map, np.ndarray)
    assert isinstance(overlay, Image.Image)
    assert attn_map.min() >= 0.0
    assert attn_map.max() <= 1.0


# ─────────────────────────────────────────────
# TEMPERATURE SCALING
# ─────────────────────────────────────────────

def test_calibration_calibrate_sums_to_one():
    """calibrate() debe retornar lista con suma = 1.0."""
    from src.models.calibration import TemperatureScaling

    cal = TemperatureScaling(temperature=1.5)
    probs = [0.6, 0.2, 0.1, 0.05, 0.05]
    calibrated = cal.calibrate(probs)
    assert abs(sum(calibrated) - 1.0) < 1e-6
    assert all(0.0 <= p <= 1.0 for p in calibrated)


def test_calibration_temperature_one_identity():
    """Con T=1.0, la calibración debe preservar el orden de probabilidades."""
    from src.models.calibration import TemperatureScaling

    cal = TemperatureScaling(temperature=1.0)
    probs = [0.5, 0.3, 0.1, 0.05, 0.05]
    calibrated = cal.calibrate(probs)
    # El orden de argmax debe mantenerse
    assert np.argmax(calibrated) == np.argmax(probs)


def test_calibration_high_temp_flattens():
    """T > 1 debe aplanar la distribución (reducir diferencia entre max y min)."""
    from src.models.calibration import TemperatureScaling

    probs = [0.9, 0.05, 0.02, 0.02, 0.01]
    cal_t1 = TemperatureScaling(temperature=1.0).calibrate(probs)
    cal_t5 = TemperatureScaling(temperature=5.0).calibrate(probs)
    # Con T=5, la distribución debe ser más plana
    assert max(cal_t5) < max(cal_t1)


def test_calibration_fit_sets_fitted():
    """fit() debe marcar _fitted=True."""
    from src.models.calibration import TemperatureScaling

    cal = TemperatureScaling()
    assert not cal.is_fitted
    probs = [[0.8, 0.1, 0.05, 0.03, 0.02]] * 20
    labels = [0] * 20
    cal.fit(probs, labels)
    assert cal.is_fitted


def test_calibration_fit_optimizes_temperature():
    """fit() debe encontrar temperatura que minimiza NLL mejor que T=1."""
    from src.models.calibration import TemperatureScaling

    # Modelo sobreconfiado: siempre predice clase 0 con 0.99
    probs = [[0.99, 0.005, 0.002, 0.002, 0.001]] * 50
    # Pero etiquetas reales son más variadas
    labels = [0] * 30 + [1] * 10 + [2] * 10
    cal = TemperatureScaling()
    cal.fit(probs, labels)
    # La temperatura óptima debe ser > 1 (modelo sobreconfiado)
    assert cal.temperature > 1.0


def test_calibration_ece_perfect_model():
    """Modelo perfecto (probs = 1.0 en clase correcta) debe tener ECE = 0."""
    from src.models.calibration import TemperatureScaling

    cal = TemperatureScaling()
    probs = [[1.0, 0.0, 0.0, 0.0, 0.0]] * 20 + [[0.0, 1.0, 0.0, 0.0, 0.0]] * 20
    labels = [0] * 20 + [1] * 20
    ece = cal.expected_calibration_error(probs, labels)
    assert ece == pytest.approx(0.0, abs=0.05)


def test_calibration_batch():
    """calibrate_batch debe procesar lista de listas sin error."""
    from src.models.calibration import TemperatureScaling

    cal = TemperatureScaling(temperature=2.0)
    batch = [[0.5, 0.3, 0.1, 0.05, 0.05], [0.1, 0.4, 0.3, 0.1, 0.1]]
    result = cal.calibrate_batch(batch)
    assert len(result) == 2
    for p_list in result:
        assert abs(sum(p_list) - 1.0) < 1e-6


# ─────────────────────────────────────────────
# FUNDUS QUALITY CHECKER
# ─────────────────────────────────────────────

def test_quality_checker_sharp_image_passes():
    """Imagen con alto contraste (alta varianza Laplaciana) debe pasar."""
    from src.preprocessing.quality_checker import FundusQualityChecker

    checker = FundusQualityChecker(threshold=20.0)
    # Imagen con tablero de ajedrez — alta nitidez garantizada
    arr = np.zeros((100, 100, 3), dtype=np.uint8)
    for i in range(100):
        for j in range(100):
            arr[i, j] = 255 if (i // 10 + j // 10) % 2 == 0 else 0
    img = Image.fromarray(arr)
    result = checker.check(img)
    assert result.passes, f"Imagen nítida debería pasar (score={result.score})"


def test_quality_checker_black_image_fails():
    """Imagen completamente negra debe fallar (campo visual insuficiente)."""
    from src.preprocessing.quality_checker import FundusQualityChecker

    checker = FundusQualityChecker(threshold=40.0)
    img = Image.fromarray(np.zeros((100, 100, 3), dtype=np.uint8))
    result = checker.check(img)
    assert not result.passes


def test_quality_checker_score_range():
    """Score debe estar en [0, 100]."""
    from src.preprocessing.quality_checker import FundusQualityChecker

    checker = FundusQualityChecker()
    for intensity in [0, 64, 128, 192, 255]:
        arr = np.ones((80, 80, 3), dtype=np.uint8) * intensity
        img = Image.fromarray(arr)
        result = checker.check(img)
        assert 0.0 <= result.score <= 100.0


def test_quality_checker_weight_validation():
    """Pesos que no suman 1.0 deben lanzar ValueError."""
    from src.preprocessing.quality_checker import FundusQualityChecker

    with pytest.raises(ValueError):
        FundusQualityChecker(weights=(0.5, 0.5, 0.5))


def test_quality_checker_result_fields():
    """QualityResult debe tener todos los campos requeridos."""
    from src.preprocessing.quality_checker import FundusQualityChecker, QualityResult

    checker = FundusQualityChecker()
    img = Image.fromarray(np.random.randint(50, 200, (80, 80, 3), dtype=np.uint8))
    result = checker.check(img)
    assert isinstance(result, QualityResult)
    assert hasattr(result, "score")
    assert hasattr(result, "passes")
    assert hasattr(result, "sharpness_score")
    assert hasattr(result, "illumination_score")
    assert hasattr(result, "field_score")
    assert hasattr(result, "details")


def test_quality_checker_custom_threshold():
    """Con threshold=0 cualquier imagen debe pasar."""
    from src.preprocessing.quality_checker import FundusQualityChecker

    checker = FundusQualityChecker(threshold=0.0)
    img = Image.fromarray(np.zeros((50, 50, 3), dtype=np.uint8))
    result = checker.check(img)
    assert result.passes


# ─────────────────────────────────────────────
# MEXICAN ADAPTER
# ─────────────────────────────────────────────

def test_mexican_adapter_basic_translation():
    """adapt_report debe traducir 'diabetic retinopathy' al español."""
    from src.models.finetuning.mexican_adapter import MexicanMedicalAdapter

    adapter = MexicanMedicalAdapter()
    english = "The patient has moderate diabetic retinopathy."
    spanish = adapter.adapt_report(english)
    assert "retinopatia diabetica moderada" in spanish.lower()


def test_mexican_adapter_generic_drug():
    """to_generic debe convertir Glucophage a metformina."""
    from src.models.finetuning.mexican_adapter import MexicanMedicalAdapter

    adapter = MexicanMedicalAdapter()
    result = adapter.to_generic(["Glucophage 850mg", "Lantus 10UI"])
    assert any("metformina" in m.lower() for m in result)
    assert any("insulina" in m.lower() or "glargina" in m.lower() for m in result)


def test_mexican_adapter_unknown_drug_unchanged():
    """Medicamento sin mapeo debe permanecer sin cambios."""
    from src.models.finetuning.mexican_adapter import MexicanMedicalAdapter

    adapter = MexicanMedicalAdapter()
    result = adapter.to_generic(["MedicamentoInexistente 100mg"])
    assert any("MedicamentoInexistente" in m for m in result)


def test_mexican_adapter_date_conversion():
    """adapt_date debe convertir MM/DD/YYYY a DD/MM/YYYY."""
    from src.models.finetuning.mexican_adapter import MexicanMedicalAdapter

    adapter = MexicanMedicalAdapter()
    result = adapter.adapt_date("02/19/2026")
    assert result == "19/02/2026"


def test_mexican_adapter_custom_terms():
    """Términos personalizados deben tener prioridad."""
    from src.models.finetuning.mexican_adapter import MexicanMedicalAdapter

    adapter = MexicanMedicalAdapter(custom_terms={"custom term": "término personalizado"})
    result = adapter.adapt_report("The custom term is important.")
    assert "término personalizado" in result or "termino personalizado" in result.lower()


# ─────────────────────────────────────────────
# MODEL QUANTIZER
# ─────────────────────────────────────────────

def test_quantizer_compression_report_fields():
    """CompressionReport debe tener todos los campos requeridos."""
    from edge.quantize import CompressionReport

    report = CompressionReport(
        original_size_mb=100.0,
        quantized_size_mb=25.0,
        compression_ratio=4.0,
        size_reduction_pct=75.0,
        method="dynamic_int8",
        expected_speedup="2x",
        accuracy_impact="<1%",
    )
    assert report.compression_ratio == 4.0
    assert report.size_reduction_pct == 75.0
    assert report.method == "dynamic_int8"


def test_quantizer_dynamic_int8_linear():
    """quantize_dynamic debe cuantizar capas Linear correctamente."""
    try:
        import torch
        import torch.nn as nn
    except ImportError:
        pytest.skip("torch no instalado")

    from edge.quantize import ModelQuantizer

    model = nn.Sequential(
        nn.Linear(32, 16),
        nn.ReLU(),
        nn.Linear(16, 5),
    )
    quantizer = ModelQuantizer(model, model_name="test_model")
    q_model = quantizer.quantize_dynamic()
    assert q_model is not None

    # Inferencia debe funcionar
    with torch.no_grad():
        x = torch.randn(2, 32)
        out = q_model(x)
    assert out.shape == (2, 5)


def test_quantizer_compression_report_ratio():
    """compression_report debe calcular ratio > 1 si el cuantizado es menor."""
    try:
        import torch
        import torch.nn as nn
    except ImportError:
        pytest.skip("torch no instalado")

    from edge.quantize import ModelQuantizer

    model = nn.Linear(128, 64)
    quantizer = ModelQuantizer(model)
    q_model = quantizer.quantize_dynamic()
    report = quantizer.compression_report(q_model)
    # El cuantizado debe ser menor o igual
    assert report.compression_ratio >= 1.0
    assert 0 <= report.size_reduction_pct <= 100


def test_quantizer_model_size_positive():
    """_model_size_mb debe retornar valor positivo para cualquier modelo."""
    try:
        import torch.nn as nn
    except ImportError:
        pytest.skip("torch no instalado")

    from edge.quantize import ModelQuantizer

    model = nn.Linear(10, 5)
    size = ModelQuantizer._model_size_mb(model)
    assert size > 0


# ─────────────────────────────────────────────
# GPC MCP CLIENT
# ─────────────────────────────────────────────

def test_gpc_client_list_conditions():
    """GPCClient debe listar al menos 5 condiciones."""
    from src.mcp.gpc_mcp import GPCClient

    client = GPCClient()
    conditions = client.list_conditions()
    assert len(conditions) >= 5
    assert "retinopatia_diabetica" in conditions
    assert "diabetes_mellitus_t2" in conditions


def test_gpc_client_get_algorithm_rd():
    """get_algorithm para RD debe retornar algoritmo con criterios de screening."""
    from src.mcp.gpc_mcp import GPCClient

    client = GPCClient()
    algo = client.get_algorithm("retinopatia_diabetica")
    assert "codigo" in algo
    assert "algoritmo" in algo
    assert "criterios_referencia_1_a_2" in algo


def test_gpc_client_referral_criteria_urgent():
    """Criterios urgentes de RD deben incluir grado 4 (proliferativa)."""
    from src.mcp.gpc_mcp import GPCClient

    client = GPCClient()
    criterios = client.get_referral_criteria("retinopatia_diabetica", urgency="urgente")
    assert isinstance(criterios, list)
    assert len(criterios) > 0
    assert any("proliferativa" in c.lower() or "proliferative" in c.lower() for c in criterios)


def test_gpc_client_invalid_condition():
    """Condición inexistente debe retornar error en el diccionario."""
    from src.mcp.gpc_mcp import GPCClient

    client = GPCClient()
    result = client.get_algorithm("condicion_que_no_existe")
    assert "error" in result


def test_gpc_client_cie10_codes_rd():
    """RD debe incluir código CIE-10 H36.0."""
    from src.mcp.gpc_mcp import GPCClient

    client = GPCClient()
    codes = client.get_cie10_codes("retinopatia_diabetica")
    assert "H36.0" in codes or any("H36" in c for c in codes)


def test_gpc_mcp_get_algorithm_tool():
    """Herramienta get_gpc_algorithm debe funcionar directamente."""
    try:
        from src.mcp.gpc_mcp import get_gpc_algorithm
    except ImportError:
        pytest.skip("FastMCP no instalado — omitiendo test de tool directo")

    result = get_gpc_algorithm("diabetes_mellitus_t2", section="metas")
    assert "metas_terapeuticas" in result
    assert "HbA1c" in result["metas_terapeuticas"]


def test_gpc_check_medication_compliance():
    """check_medication_compliance debe identificar metformina como primera línea."""
    try:
        from src.mcp.gpc_mcp import check_medication_compliance
    except ImportError:
        pytest.skip("FastMCP no instalado")

    result = check_medication_compliance(
        condition="diabetes_mellitus_t2",
        prescribed_medications=["metformina 850mg", "enalapril 5mg"],
    )
    assert "compliance_score" in result
    assert result["compliance_score"] >= 0.0
    assert isinstance(result["first_line_present"], list)


# ─────────────────────────────────────────────
# LITERT CONVERTER
# ─────────────────────────────────────────────

def test_litert_converter_init():
    """LiteRTConverter debe inicializarse sin excepción."""
    from edge.litert_convert import LiteRTConverter

    converter = LiteRTConverter(
        model_path="models/medsiglip",
        output_dir="models/edge_test",
        image_size=(224, 224),
    )
    assert converter.image_size == (224, 224)
    assert converter.output_dir.name == "edge_test"


def test_litert_conversion_result_dataclass():
    """ConversionResult debe construirse con todos los campos."""
    from edge.litert_convert import ConversionResult

    result = ConversionResult(
        source_path="models/medsiglip",
        output_path="models/edge/model.pt",
        format="torchscript",
        input_shape=(1, 3, 384, 384),
        output_size_mb=450.0,
        quantized=True,
        quantization_bits=8,
        notes=["vision_encoder_only"],
    )
    assert result.format == "torchscript"
    assert result.quantized is True
    assert result.quantization_bits == 8


# ─────────────────────────────────────────────
# STREAMLIT APP (import check)
# ─────────────────────────────────────────────

def test_streamlit_app_data_generation():
    """_generate_daily_cases debe generar datos consistentes."""
    pytest.importorskip("streamlit", reason="streamlit no instalado")

    from app.streamlit_app import _generate_daily_cases

    records = _generate_daily_cases(days=7, base_cases=10)
    assert len(records) > 0
    assert all("fecha" in r for r in records)
    assert all("grado" in r for r in records)
    assert all(0 <= r["grado"] <= 4 for r in records)


def test_streamlit_apply_filters():
    """apply_filters debe filtrar correctamente por clínica y grado."""
    pytest.importorskip("streamlit", reason="streamlit no instalado")

    from app.streamlit_app import _generate_daily_cases, apply_filters

    records = _generate_daily_cases(days=5, base_cases=20)
    clinicas = list({r["clinica"] for r in records})

    if clinicas:
        filtered = apply_filters(records, {"clinica": [clinicas[0]], "grados": [0, 1, 2, 3, 4]})
        assert all(r["clinica"] == clinicas[0] for r in filtered)

    # Filtrar solo grado 0
    filtered_0 = apply_filters(records, {"clinica": [], "grados": [0]})
    assert all(r["grado"] == 0 for r in filtered_0)


# ─────────────────────────────────────────────────────────────────────────────
# Tests: DataProtectionManager (LFPDPPP / ARCO)
# ─────────────────────────────────────────────────────────────────────────────

class TestDataProtection:
    """Tests para src/compliance/data_protection.py."""

    # 32 bytes expresados como 64 chars hexadecimales (requerido por AES-256)
    _HEX_KEY = "aa" * 32

    def _make_manager(self, tmp_path):
        from src.compliance.data_protection import DataProtectionManager
        log_path = str(tmp_path / "audit.jsonl")
        return DataProtectionManager(
            encryption_key=self._HEX_KEY,
            audit_log_path=log_path,
            responsible_entity="RetinAI Test",
        )

    def _make_state(self):
        return {
            "patient_id": "PAT-001",
            "patient_name": "Juan Pérez García",
            "curp": "PEGJ800101HDFRRL09",
            "age": 45,
            "sex": "masculino",
            "state": "Jalisco",
            "dr_grade": 2,
            "triage_level": "amarillo",
            "clinical_note": "Nota de prueba con información clínica.",
        }

    def test_anonymize_removes_pii(self, tmp_path):
        """anonymize() debe sustituir campos PII por el placeholder."""
        mgr = self._make_manager(tmp_path)
        state = self._make_state()
        anon = mgr.anonymize(state)
        assert anon["patient_name"] == "[DATO PROTEGIDO]"
        assert anon["curp"] == "[DATO PROTEGIDO]"
        assert anon["patient_id"] == "[DATO PROTEGIDO]"

    def test_anonymize_preserves_research_safe_fields(self, tmp_path):
        """anonymize() debe conservar campos no-PII y convertir sensibles a bool."""
        mgr = self._make_manager(tmp_path)
        state = self._make_state()
        anon = mgr.anonymize(state)
        assert anon["age"] == 45         # No es PII ni sensible → se conserva
        assert anon["sex"] == "masculino"
        # dr_grade es sensitive → se convierte a bool(2) = True
        assert anon["dr_grade"] is True

    def test_pseudonymize_returns_consistent_ids(self, tmp_path):
        """pseudonymize() debe retornar IDs consistentes para el mismo paciente."""
        mgr = self._make_manager(tmp_path)
        state = self._make_state()
        pseudo1 = mgr.pseudonymize(state, salt="test_salt")
        pseudo2 = mgr.pseudonymize(state, salt="test_salt")
        assert pseudo1["patient_id"] == pseudo2["patient_id"]
        assert pseudo1["patient_id"].startswith("PSEU-")

    def test_pseudonymize_different_salt_gives_different_id(self, tmp_path):
        """pseudonymize() con distintas sales debe dar IDs distintos."""
        mgr = self._make_manager(tmp_path)
        state = self._make_state()
        pseudo1 = mgr.pseudonymize(state, salt="salt_a")
        pseudo2 = mgr.pseudonymize(state, salt="salt_b")
        assert pseudo1["patient_id"] != pseudo2["patient_id"]

    def test_redact_report_masks_curp(self, tmp_path):
        """redact_report() debe enmascarar CURP en texto libre."""
        mgr = self._make_manager(tmp_path)
        report = "Paciente con CURP PEGJ800101HDFRRL09 diagnosticado con RD grado 2."
        redacted = mgr.redact_report(report)
        assert "PEGJ800101HDFRRL09" not in redacted
        # El placeholder específico para CURP es [CURP PROTEGIDA]
        assert "[CURP PROTEGIDA]" in redacted

    def test_encrypt_decrypt_roundtrip(self, tmp_path):
        """encrypt()/decrypt() roundtrip con AES-GCM si PyCryptodome disponible."""
        try:
            from Crypto.Cipher import AES as _AES  # noqa: F401
            has_crypto = True
        except ImportError:
            has_crypto = False

        mgr = self._make_manager(tmp_path)
        original = "Informacion medica confidencial: RD grado 3."
        encrypted = mgr.encrypt(original)
        assert encrypted != original

        if has_crypto:
            # Con AES-GCM: roundtrip real
            decrypted = mgr.decrypt(encrypted)
            assert decrypted == original
        else:
            # Sin PyCryptodome: fallback SHA-256 no es reversible
            assert encrypted.startswith("HASH:")

    def test_encrypt_produces_different_ciphertext_each_time(self, tmp_path):
        """encrypt() con AES-GCM produce ciphertext diferente (nonce único)."""
        try:
            from Crypto.Cipher import AES as _AES  # noqa: F401
            has_crypto = True
        except ImportError:
            has_crypto = False

        mgr = self._make_manager(tmp_path)
        msg = "mismo mensaje"
        enc1 = mgr.encrypt(msg)
        enc2 = mgr.encrypt(msg)

        if has_crypto:
            # AES-GCM con nonce aleatorio → ciphertext distinto cada vez
            assert enc1 != enc2
        else:
            # SHA-256 fallback → siempre el mismo hash (determinístico)
            assert enc1 == enc2

    def test_generate_privacy_notice_has_required_fields(self, tmp_path):
        """generate_privacy_notice() debe retornar objeto con campos LFPDPPP."""
        mgr = self._make_manager(tmp_path)
        # Parámetro correcto: include_ai_processing (no include_ai)
        notice = mgr.generate_privacy_notice(include_ai_processing=True)
        assert notice.responsible_entity == "RetinAI Test"
        assert len(notice.sensitive_data_collected) > 0
        assert len(notice.data_purpose) > 0
        assert notice.arco_contact is not None
        assert any("inteligencia" in p.lower() for p in notice.data_purpose)

    def test_render_privacy_notice_text_is_string(self, tmp_path):
        """render_privacy_notice_text() debe retornar texto no vacío."""
        mgr = self._make_manager(tmp_path)
        notice = mgr.generate_privacy_notice()
        text = mgr.render_privacy_notice_text(notice)
        assert isinstance(text, str)
        assert len(text) > 100
        assert "LFPDPPP" in text or "privacidad" in text.lower()

    def test_register_arco_request_returns_dataclass(self, tmp_path):
        """register_arco_request() debe retornar ARCORequest con deadline."""
        mgr = self._make_manager(tmp_path)
        req = mgr.register_arco_request(
            right="acceso",
            patient_id="PAT-001",
            requester_name="Juan Pérez",
            contact_email="paciente@example.com",
            justification="Solicito copia de mi expediente.",
        )
        assert req.right == "acceso"
        assert req.patient_id == "PAT-001"
        assert req.request_id is not None
        # Deadline debe ser ≥15 días hábiles (≥20 días calendario aprox)
        from datetime import datetime
        deadline = datetime.fromisoformat(req.response_deadline)
        submitted = datetime.fromisoformat(req.requested_at)
        assert (deadline - submitted).days >= 15

    def test_log_data_access_creates_audit_entry(self, tmp_path):
        """log_data_access() debe escribir una entrada en el log de auditoría."""
        mgr = self._make_manager(tmp_path)
        # Parámetro correcto: fields_accessed (no fields)
        entry = mgr.log_data_access(
            patient_id="PAT-001",
            actor_id="MED-007",
            fields_accessed=["dr_grade", "clinical_note"],
            purpose="consulta_clinica",
        )
        assert entry.patient_id == "PAT-001"
        assert entry.actor_id == "MED-007"
        assert entry.entry_hash is not None

    def test_verify_audit_chain_on_clean_log(self, tmp_path):
        """verify_audit_chain() debe retornar True para un log íntegro."""
        mgr = self._make_manager(tmp_path)
        mgr.log_data_access("PAT-001", "MED-001", fields_accessed=["age"], purpose="consulta")
        mgr.log_data_access("PAT-002", "MED-001", fields_accessed=["dr_grade"], purpose="tamizaje")
        assert mgr.verify_audit_chain() is True

    def test_get_audit_summary_structure(self, tmp_path):
        """get_audit_summary() debe retornar dict con total_entries."""
        mgr = self._make_manager(tmp_path)
        mgr.log_data_access("PAT-001", "MED-001", fields_accessed=["age"], purpose="consulta")
        summary = mgr.get_audit_summary()
        assert "total_entries" in summary
        assert summary["total_entries"] >= 1

    def test_minimize_for_research_keeps_only_safe_fields(self, tmp_path):
        """minimize_for_research() debe conservar solo campos seguros."""
        mgr = self._make_manager(tmp_path)
        state = self._make_state()
        minimal = mgr.minimize_for_research(state)
        # Campos PII no deben estar
        assert "patient_name" not in minimal
        assert "curp" not in minimal
        # Campos seguros sí deben estar
        assert "age" in minimal or "dr_grade" in minimal

    def test_singleton_returns_same_instance(self, monkeypatch):
        """get_data_protection_manager() debe retornar siempre la misma instancia."""
        import src.compliance.data_protection as dp_module
        # Resetear singleton previo
        dp_module._default_manager = None
        # DATA_ENCRYPTION_KEY debe ser 64 chars hex (32 bytes)
        monkeypatch.setenv("DATA_ENCRYPTION_KEY", "bb" * 32)
        from src.compliance.data_protection import get_data_protection_manager
        mgr1 = get_data_protection_manager()
        mgr2 = get_data_protection_manager()
        assert mgr1 is mgr2
        # Restaurar para no afectar otros tests
        dp_module._default_manager = None


# ─────────────────────────────────────────────────────────────────────────────
# Tests: NOM024Validator (NOM-024-SSA3-2012)
# ─────────────────────────────────────────────────────────────────────────────

class TestNOM024Validator:
    """Tests para src/compliance/nom_024.py."""

    def _make_validator(self):
        from src.compliance.nom_024 import NOM024Validator
        return NOM024Validator()

    def _make_metadata(self):
        import uuid as _uuid
        from src.compliance.nom_024 import ECEMetadata
        return ECEMetadata(
            document_id=str(_uuid.uuid4()),  # UUID válido requerido
            document_type="CONS",
            creation_datetime="2026-02-19T10:00:00",
            institution_clues="JA02AB000001",
            institution_name="IMSS UMF 42 Guadalajara",
            author_cedula="1234567",
            author_name="Dr. Juan Ramírez López",
            patient_curp="PEGJ800101HDFRRL09",
            patient_id_local="PAT-001",
            confidentiality="N",
            language="es-MX",
        )

    def test_validate_metadata_valid(self):
        """validate_metadata() debe pasar con un ECEMetadata correcto."""
        validator = self._make_validator()
        metadata = self._make_metadata()
        is_valid, errors = validator.validate_metadata(metadata)
        assert is_valid is True
        assert len(errors) == 0

    def test_validate_metadata_invalid_clues(self):
        """validate_metadata() debe detectar CLUES con formato incorrecto."""
        validator = self._make_validator()
        metadata = self._make_metadata()
        metadata.institution_clues = "INVALIDO"
        is_valid, errors = validator.validate_metadata(metadata)
        assert is_valid is False
        assert any("CLUES" in e for e in errors)

    def test_validate_metadata_invalid_curp(self):
        """validate_metadata() debe detectar CURP inválido."""
        validator = self._make_validator()
        metadata = self._make_metadata()
        metadata.patient_curp = "CURP_INVALIDO"
        is_valid, errors = validator.validate_metadata(metadata)
        assert is_valid is False
        assert any("CURP" in e for e in errors)

    def test_validate_metadata_invalid_document_type(self):
        """validate_metadata() debe rechazar tipos de documento desconocidos."""
        validator = self._make_validator()
        metadata = self._make_metadata()
        metadata.document_type = "INVALIDO"
        is_valid, errors = validator.validate_metadata(metadata)
        assert is_valid is False
        assert any("document_type" in e or "tipo" in e.lower() for e in errors)

    def test_validate_vital_signs_valid(self):
        """validate_vital_signs() debe pasar con signos vitales en rango."""
        validator = self._make_validator()
        vitals = {
            "systolic_bp": 120,
            "diastolic_bp": 80,
            "heart_rate": 72,
            "respiratory_rate": 16,
            "temperature": 36.5,
            "oxygen_saturation": 98,
            "weight": 70,
            "height": 170,
        }
        is_valid, errors, warnings = validator.validate_vital_signs(vitals)
        assert is_valid is True
        assert len(errors) == 0

    def test_validate_vital_signs_out_of_range(self):
        """validate_vital_signs() debe detectar valores fuera de rango como errores o warnings."""
        validator = self._make_validator()
        vitals = {
            "systolic_bp": 500,  # Fuera de rango habitual
            "oxygen_saturation": 30,  # Imposible fisiológicamente (< 50)
        }
        is_valid, errors, warnings = validator.validate_vital_signs(vitals)
        # SpO2 < 50 es error; systolic_bp alto es warning
        assert not is_valid or len(warnings) > 0
        assert len(errors) > 0 or len(warnings) > 0

    def test_validate_clues_valid(self):
        """validate_clues() debe aceptar CLUES con formato correcto."""
        from src.compliance.nom_024 import NOM024Validator
        assert NOM024Validator.validate_clues("JA02AB000001") is True
        assert NOM024Validator.validate_clues("DF01XY999999") is True

    def test_validate_clues_invalid(self):
        """validate_clues() debe rechazar CLUES con formato incorrecto."""
        from src.compliance.nom_024 import NOM024Validator
        assert NOM024Validator.validate_clues("INVALIDO") is False
        assert NOM024Validator.validate_clues("") is False
        assert NOM024Validator.validate_clues("JA02AB0000") is False  # <12 chars

    def test_validate_curp_valid(self):
        """validate_curp() debe aceptar CURP con formato válido."""
        from src.compliance.nom_024 import NOM024Validator
        assert NOM024Validator.validate_curp("PEGJ800101HDFRRL09") is True

    def test_validate_curp_invalid(self):
        """validate_curp() debe rechazar CURP con formato incorrecto."""
        from src.compliance.nom_024 import NOM024Validator
        assert NOM024Validator.validate_curp("INVALIDO") is False
        assert NOM024Validator.validate_curp("") is False

    def test_get_loinc_code_known_vital(self):
        """get_loinc_code() debe retornar código LOINC para campo conocido."""
        from src.compliance.nom_024 import NOM024Validator
        code = NOM024Validator.get_loinc_code("systolic_bp")
        assert code is not None
        assert code == "8480-6"

    def test_get_loinc_code_unknown_field(self):
        """get_loinc_code() debe retornar None para campo desconocido."""
        from src.compliance.nom_024 import NOM024Validator
        assert NOM024Validator.get_loinc_code("campo_inexistente") is None

    def test_get_ucum_unit_known_vital(self):
        """get_ucum_unit() debe retornar unidad UCUM para campo conocido."""
        from src.compliance.nom_024 import NOM024Validator
        unit = NOM024Validator.get_ucum_unit("heart_rate")
        assert unit is not None
        assert unit == "/min"

    def test_generate_ece_metadata_returns_dataclass(self):
        """generate_ece_metadata() debe retornar ECEMetadata con ID único."""
        validator = self._make_validator()
        meta = validator.generate_ece_metadata(
            patient_curp="PEGJ800101HDFRRL09",
            patient_id="PAT-001",
            author_cedula="1234567",
            author_name="Dr. Juan Ramírez",
            institution_clues="JA02AB000001",
            institution_name="IMSS UMF 42",
            document_type="CONS",
        )
        from src.compliance.nom_024 import ECEMetadata
        assert isinstance(meta, ECEMetadata)
        assert meta.patient_curp == "PEGJ800101HDFRRL09"
        assert meta.document_id is not None and len(meta.document_id) > 0

    def test_to_fhir_composition_stub_has_required_fields(self):
        """to_fhir_composition_stub() debe retornar dict FHIR Composition."""
        validator = self._make_validator()
        metadata = self._make_metadata()
        stub = validator.to_fhir_composition_stub(metadata)
        assert stub["resourceType"] == "Composition"
        assert "status" in stub
        assert "type" in stub
        assert "subject" in stub

    def test_validate_ece_structure_with_minimal_doc(self):
        """validate_ece_structure() debe retornar resultado con campos esperados."""
        import uuid as _uuid
        validator = self._make_validator()
        doc = {
            "metadata": {
                "document_id": str(_uuid.uuid4()),
                "document_type": "CONS",
                "creation_datetime": "2026-02-19T10:00:00",
                "institution_clues": "JA02AB000001",
                "institution_name": "IMSS UMF 42",
                "author_cedula": "1234567",
                "author_name": "Dr. Juan Ramírez",
                "patient_curp": "PEGJ800101HDFRRL09",
                "patient_id_local": "PAT-001",
                "confidentiality": "N",
                "language": "es-MX",
            },
            "sections": {
                "motivo_consulta": "Tamizaje retinopático anual.",
                "exploracion_fisica": {"signos_vitales": {}},
            },
        }
        result = validator.validate_ece_structure(doc)
        from src.compliance.nom_024 import NOM024ValidationResult
        assert isinstance(result, NOM024ValidationResult)
        assert result.score >= 0.0
        assert result.score <= 1.0

    def test_check_interoperability_returns_report(self):
        """check_interoperability() debe retornar InteroperabilityReport."""
        validator = self._make_validator()
        state = {
            "patient_id": "PAT-001",
            "curp": "PEGJ800101HDFRRL09",
            "clinic_id": "JA02AB000001",
            "dr_grade": 2,
            "vital_signs": {"systolic_bp": 120, "diastolic_bp": 80},
        }
        report = validator.check_interoperability(state)
        from src.compliance.nom_024 import InteroperabilityReport
        assert isinstance(report, InteroperabilityReport)
        assert isinstance(report.fhir_r4_compatible, bool)
        assert isinstance(report.hl7_compatible, bool)


# ─────────────────────────────────────────────────────────────────────────────
# Tests: MediaPipeBundler
# ─────────────────────────────────────────────────────────────────────────────

class TestMediaPipeBundler:
    """Tests para edge/mediapipe_bundle.py."""

    def _make_bundler(self, tmp_path):
        from edge.mediapipe_bundle import MediaPipeBundler
        return MediaPipeBundler(
            model_dir=".",
            output_dir=str(tmp_path / "artifacts"),
            siglip_model_path="nonexistent_siglip_path",  # Fuerza sintético
        )

    def test_compute_text_embeddings_synthetic_shape(self, tmp_path):
        """compute_text_embeddings() sin modelo debe generar (5, 1152) float32."""
        bundler = self._make_bundler(tmp_path)
        path = bundler.compute_text_embeddings()
        import numpy as np
        arr = np.load(path)
        assert arr.shape == (5, 1152)
        assert arr.dtype == np.float32

    def test_compute_text_embeddings_normalized(self, tmp_path):
        """Los embeddings sintéticos deben estar normalizados (norma ≈ 1)."""
        import numpy as np
        bundler = self._make_bundler(tmp_path)
        path = bundler.compute_text_embeddings()
        arr = np.load(path)
        norms = np.linalg.norm(arr, axis=1)
        np.testing.assert_allclose(norms, np.ones(5), atol=1e-5)

    def test_compute_text_embeddings_reproducible(self, tmp_path):
        """Embeddings sintéticos deben ser reproducibles (mismo seed)."""
        import numpy as np
        bundler = self._make_bundler(tmp_path)
        path1 = bundler.compute_text_embeddings(output_name="emb1.npy")
        path2 = bundler.compute_text_embeddings(output_name="emb2.npy")
        arr1 = np.load(path1)
        arr2 = np.load(path2)
        np.testing.assert_array_equal(arr1, arr2)

    def test_write_labels_creates_file(self, tmp_path):
        """write_labels() debe crear archivo con 5 etiquetas."""
        from pathlib import Path as _Path
        bundler = self._make_bundler(tmp_path)
        path = bundler.write_labels()
        labels = _Path(path).read_text(encoding="utf-8").strip().split("\n")
        assert len(labels) == 5
        assert "Grado 0" in labels[0] or "Sin" in labels[0]

    def test_export_tflite_creates_file(self, tmp_path):
        """export_tflite() debe crear un archivo .tflite (stub si no hay modelo)."""
        from pathlib import Path as _Path
        bundler = self._make_bundler(tmp_path)
        path = bundler.export_tflite()
        assert _Path(path).exists()
        assert _Path(path).stat().st_size > 0

    def test_build_bundle_creates_all_artifacts(self, tmp_path):
        """build_bundle() debe crear todos los artefactos del bundle."""
        from pathlib import Path as _Path
        bundler = self._make_bundler(tmp_path)
        artifacts = bundler.build_bundle(quantize=False)
        assert artifacts.tflite_path and _Path(artifacts.tflite_path).exists()
        assert artifacts.labels_path and _Path(artifacts.labels_path).exists()
        assert artifacts.embeddings_path and _Path(artifacts.embeddings_path).exists()
        assert artifacts.task_bundle_path and _Path(artifacts.task_bundle_path).exists()
        assert artifacts.metadata_path and _Path(artifacts.metadata_path).exists()

    def test_task_bundle_is_valid_zip(self, tmp_path):
        """El bundle .task debe ser un ZIP válido con archivos requeridos."""
        import zipfile
        bundler = self._make_bundler(tmp_path)
        artifacts = bundler.build_bundle(quantize=False)
        assert zipfile.is_zipfile(artifacts.task_bundle_path)
        with zipfile.ZipFile(artifacts.task_bundle_path) as zf:
            names = zf.namelist()
        assert "model.tflite" in names
        assert "labels.txt" in names
        assert "embeddings.npy" in names
        assert "metadata.json" in names

    def test_verify_bundle_returns_valid_true(self, tmp_path):
        """verify_bundle() debe retornar valid=True para un bundle correcto."""
        bundler = self._make_bundler(tmp_path)
        artifacts = bundler.build_bundle(quantize=False)
        result = bundler.verify_bundle(artifacts.task_bundle_path)
        assert result["valid"] is True
        assert len(result["errors"]) == 0

    def test_verify_bundle_missing_file(self, tmp_path):
        """verify_bundle() debe detectar archivos faltantes en el bundle."""
        import zipfile
        from pathlib import Path as _Path
        bundler = self._make_bundler(tmp_path)
        # Crear un ZIP incompleto (sin embeddings.npy)
        bad_bundle = str(tmp_path / "artifacts" / "bad.task")
        _Path(bad_bundle).parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(bad_bundle, "w") as zf:
            zf.writestr("model.tflite", b"TFL3" + bytes(64))
            zf.writestr("labels.txt", "clase0\nclase1")
            # Sin embeddings.npy ni metadata.json
        result = bundler.verify_bundle(bad_bundle)
        assert result["valid"] is False
        assert len(result["errors"]) > 0

    def test_verify_bundle_nonexistent_file(self, tmp_path):
        """verify_bundle() con archivo inexistente debe retornar valid=False."""
        bundler = self._make_bundler(tmp_path)
        result = bundler.verify_bundle("/nonexistent/path/bundle.task")
        assert result["valid"] is False

    def test_cosine_classify_returns_valid_structure(self):
        """cosine_classify() debe retornar dict con scores, clase y confianza."""
        import numpy as np
        from edge.mediapipe_bundle import MediaPipeBundler, EMBEDDING_DIM

        # Embedding de imagen sintético
        rng = np.random.default_rng(42)
        img_emb = rng.standard_normal(EMBEDDING_DIM).astype(np.float32)
        img_emb /= np.linalg.norm(img_emb)

        # Text embeddings sintéticos (5 clases)
        text_emb = rng.standard_normal((5, EMBEDDING_DIM)).astype(np.float32)
        text_emb /= np.linalg.norm(text_emb, axis=1, keepdims=True)

        result = MediaPipeBundler.cosine_classify(img_emb, text_emb)

        assert "scores" in result
        assert "predicted_class" in result
        assert "predicted_label" in result
        assert "confidence" in result
        assert len(result["scores"]) == 5
        assert abs(sum(result["scores"]) - 1.0) < 1e-5  # softmax suma 1
        assert 0 <= result["predicted_class"] <= 4
        assert 0.0 <= result["confidence"] <= 1.0

    def test_cosine_classify_most_similar_class_wins(self):
        """cosine_classify() debe elegir la clase con mayor similitud coseno."""
        import numpy as np
        from edge.mediapipe_bundle import MediaPipeBundler, EMBEDDING_DIM

        # Crear texto embeddings como vectores base canónicos (casi ortogonales)
        text_emb = np.zeros((5, EMBEDDING_DIM), dtype=np.float32)
        for i in range(5):
            text_emb[i, i * 10] = 1.0  # Vectores ortogonales

        # Imagen similar a clase 2
        img_emb = np.zeros(EMBEDDING_DIM, dtype=np.float32)
        img_emb[2 * 10] = 1.0

        result = MediaPipeBundler.cosine_classify(img_emb, text_emb)
        assert result["predicted_class"] == 2

    def test_bundle_metadata_json_valid(self, tmp_path):
        """metadata.json del bundle debe contener campos críticos."""
        from pathlib import Path as _Path
        import json
        bundler = self._make_bundler(tmp_path)
        artifacts = bundler.build_bundle(quantize=False)
        meta = json.loads(_Path(artifacts.metadata_path).read_text(encoding="utf-8"))
        assert meta["name"] == "RetinAI-DR-Classifier"
        assert meta["num_classes"] == 5
        assert meta["embedding_dim"] == 1152
        assert meta["language"] == "es-MX"
        assert meta["country"] == "MX"

    def test_sha256_manifest_created(self, tmp_path):
        """build_bundle() debe crear el manifiesto SHA256SUMS.txt."""
        from pathlib import Path as _Path
        bundler = self._make_bundler(tmp_path)
        artifacts = bundler.build_bundle(quantize=False)
        manifest_path = _Path(str(tmp_path / "artifacts")) / "SHA256SUMS.txt"
        assert manifest_path.exists()
        content = manifest_path.read_text()
        assert len(content.strip()) > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
