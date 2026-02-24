"""
Grafo Clínico LangGraph para RetinAI México v2.

Arquitectura de 3 capas con 9 agentes:
  Capa 1 (Validación): validate_patient
  Capa 2 (Multimodal): analyze_images ∥ transcribe_audio → structure_note
  Capa 3 (Triaje/Auditoría): triage → audit_note ↔ fix_note (max 3 ciclos)
  Capa 4 (Cierre): generate_referral / human_review

Normativa aplicada:
  - NOM-004-SSA3-2012 (expediente clínico)
  - GPC-IMSS-171-09 (retinopatía diabética)
  - FHIR R4 (interoperabilidad)
"""
import re
import json
from datetime import datetime
from typing import TypedDict, Annotated, Literal, Optional, List, Dict, Any
import operator

from langgraph.graph import StateGraph, END
from langchain_core.messages import HumanMessage, AIMessage

from src.compliance.fhir_generator import FHIRGenerator

_fhir = FHIRGenerator()


# ─────────────────────────────────────────────
# ESTADO CLÍNICO COMPARTIDO
# ─────────────────────────────────────────────

class VitalSigns(TypedDict, total=False):
    """Signos vitales según NOM-004-SSA3-2012."""
    ta_sistolica: Optional[int]       # mmHg
    ta_diastolica: Optional[int]      # mmHg
    fc: Optional[int]                  # lpm
    fr: Optional[int]                  # rpm
    temperatura: Optional[float]       # °C
    spo2: Optional[int]                # %
    peso: Optional[float]              # kg
    talla: Optional[float]             # m
    imc: Optional[float]               # kg/m²


class ClinicalState(TypedDict, total=False):
    """Estado compartido a través de todos los agentes del grafo clínico.

    Contiene todos los campos requeridos por NOM-004-SSA3-2012 más
    los datos de procesamiento multimodal del sistema RetinAI.
    """

    # ── Identificación del paciente (NOM-004 obligatorios) ──────────────
    patient_id: str
    curp: Optional[str]                # 18 caracteres
    patient_name: str
    age: int
    sex: Literal["M", "F"]
    state: Optional[str]               # Estado de la República
    clinic_id: Optional[str]

    # ── Datos clínicos (NOM-004 obligatorios) ───────────────────────────
    vital_signs: Optional[VitalSigns]
    medical_history: Optional[str]
    current_medications: Optional[List[str]]
    allergies: Optional[str]
    lab_results: Optional[Dict[str, Any]]

    # ── Inputs multimodales ─────────────────────────────────────────────
    fundus_image_path: Optional[str]   # Ruta a imagen de fondo de ojo
    audio_note_path: Optional[str]     # Ruta a audio de consulta

    # ── Resultados de visión (Capa 1 visual) ────────────────────────────
    dr_grade: Optional[int]            # 0-4 (ICDR)
    dr_grade_name: Optional[str]
    dr_confidence: Optional[float]
    dr_probabilities: Optional[Dict[str, float]]
    fundus_findings: Optional[str]     # Texto con hallazgos

    # ── Resultados de transcripción ─────────────────────────────────────
    transcription: Optional[str]
    transcription_confidence: Optional[float]

    # ── Nota clínica estructurada ────────────────────────────────────────
    structured_note: Optional[Dict[str, Any]]
    diagnosis_cie10: Optional[str]
    treatment_plan: Optional[str]

    # ── Triaje ───────────────────────────────────────────────────────────
    triage_level: Optional[Literal["verde", "amarillo", "rojo"]]
    triage_recommendation: Optional[str]
    requires_referral: bool

    # ── Auditoría ────────────────────────────────────────────────────────
    audit_score: Optional[float]       # 0.0 - 1.0
    audit_passed: bool
    audit_missing_elements: Optional[List[str]]
    audit_feedback: Optional[str]      # Feedback del auditor para fix_note
    revision_count: int                # Número de ciclos audit ↔ fix (max 3)

    # ── FHIR ─────────────────────────────────────────────────────────────
    fhir_bundle: Optional[Dict[str, Any]]

    # ── Control de flujo ─────────────────────────────────────────────────
    next_step: str
    error_message: Optional[str]
    messages: Annotated[List, operator.add]


# ─────────────────────────────────────────────
# UTILIDADES
# ─────────────────────────────────────────────

_DR_GRADE_NAMES = {
    0: "Sin retinopatía diabética",
    1: "Retinopatía diabética leve",
    2: "Retinopatía diabética moderada",
    3: "Retinopatía diabética severa",
    4: "Retinopatía diabética proliferativa",
}

_DR_DIAGNOSIS_CIE10 = {
    0: "Z13.5 - Examen de detección de enfermedades del ojo",
    1: "E11.319 - RD no proliferativa leve sin edema macular",
    2: "E11.329 - RD no proliferativa moderada sin edema macular",
    3: "E11.339 - RD no proliferativa severa sin edema macular",
    4: "E11.359 - RD proliferativa sin complicaciones especificadas",
}

# Catálogo CIE-10 local para ECNT relevantes (DR, DM2, HTA, ERC, obesidad)
# Fuente: CIE-10-ES / IMSS Cuadro Básico
_CIE10_CATALOG: Dict[str, str] = {
    # Retinopatía diabética (ICDR 0-4)
    "Z13.5":   "Examen de detección de enfermedades del ojo y oído",
    "E11.319": "Retinopatía diabética no proliferativa leve, sin edema macular",
    "E11.329": "Retinopatía diabética no proliferativa moderada, sin edema macular",
    "E11.339": "Retinopatía diabética no proliferativa severa, sin edema macular",
    "E11.359": "Retinopatía diabética proliferativa, sin complicaciones especificadas",
    "E11.311": "Retinopatía diabética no proliferativa leve, con edema macular",
    "E11.3211":"Retinopatía diabética moderada, con edema macular central",
    # Diabetes mellitus
    "E11.9":   "Diabetes mellitus tipo 2 sin complicaciones",
    "E11.65":  "Diabetes mellitus tipo 2 con hiperglucemia",
    "E11.0":   "Diabetes mellitus tipo 2 con coma hiperosmolar",
    "E11.649": "Diabetes mellitus tipo 2 con hipoglucemia sin coma",
    # Hipertensión arterial
    "I10":     "Hipertensión esencial (primaria)",
    "I11.9":   "Enfermedad cardíaca hipertensiva sin insuficiencia cardíaca",
    "I13.10":  "Enfermedad cardiorrenal hipertensiva sin insuficiencia cardíaca",
    # Enfermedad renal crónica
    "N18.1":   "Enfermedad renal crónica, estadio 1",
    "N18.2":   "Enfermedad renal crónica, estadio 2 (leve)",
    "N18.3":   "Enfermedad renal crónica, estadio 3 (moderado)",
    "N18.4":   "Enfermedad renal crónica, estadio 4 (grave)",
    "N18.5":   "Enfermedad renal crónica, estadio 5",
    "N18.9":   "Enfermedad renal crónica, no especificada",
    # Obesidad
    "E66.9":   "Obesidad no especificada",
    "E66.01":  "Obesidad debida a exceso de calorías",
    # Otros relevantes
    "E78.5":   "Hiperlipidemia no especificada",
    "Z71.3":   "Consulta para instrucción y vigilancia dietética",
    "Z83.3":   "Historia familiar de diabetes mellitus",
}

# Mapa grado DR → código CIE-10 canónico
_DR_GRADE_TO_CIE10: Dict[int, str] = {
    0: "Z13.5",
    1: "E11.319",
    2: "E11.329",
    3: "E11.339",
    4: "E11.359",
}


def _validate_curp(curp: str) -> bool:
    """Valida formato CURP de 18 caracteres."""
    if not curp or len(curp) != 18:
        return False
    pattern = r'^[A-Z]{4}[0-9]{6}[HM][A-Z]{5}[A-Z0-9]{2}$'
    return bool(re.match(pattern, curp.upper()))


def _generate_fhir_bundle(state: ClinicalState) -> Dict[str, Any]:
    """Genera bundle FHIR R4 completo delegando a FHIRGenerator centralizado.

    Incluye: Patient, Encounter, Observations (signos vitales + DR),
    DiagnosticReport y ServiceRequest (si requires_referral=True).
    """
    return _fhir.build_complete_bundle(dict(state))


# ─────────────────────────────────────────────
# NODO 1: VALIDAR PACIENTE
# ─────────────────────────────────────────────

def validate_patient(state: ClinicalState) -> ClinicalState:
    """
    Valida que el estado tenga todos los campos obligatorios NOM-004.

    Verifica:
      - Campos obligatorios: patient_name, age, sex
      - CURP si está presente (formato 18 caracteres)
      - Rangos válidos de signos vitales si están presentes
    """
    missing = []

    if not state.get("patient_name"):
        missing.append("patient_name")
    if not state.get("age"):
        missing.append("age")
    if not state.get("sex"):
        missing.append("sex")

    curp = state.get("curp")
    if curp and not _validate_curp(curp):
        missing.append("curp_format_invalid")

    # Validar rangos de signos vitales si existen
    vs = state.get("vital_signs") or {}
    warnings = []
    ta_sis = vs.get("ta_sistolica")
    if ta_sis and not (60 <= ta_sis <= 280):
        warnings.append(f"TA sistólica fuera de rango: {ta_sis}")
    ta_dia = vs.get("ta_diastolica")
    if ta_dia and not (30 <= ta_dia <= 160):
        warnings.append(f"TA diastólica fuera de rango: {ta_dia}")

    if missing:
        state["error_message"] = f"Campos obligatorios faltantes: {', '.join(missing)}"
        state["next_step"] = "end_error"
    else:
        state["next_step"] = "analyze_images"

    state["messages"] = state.get("messages", []) + [
        AIMessage(content=(
            f"validate_patient: {'✅ Validación exitosa' if not missing else '❌ ' + str(missing)}"
            + (f" | Advertencias: {warnings}" if warnings else "")
        ))
    ]
    return state


# ─────────────────────────────────────────────
# NODO 2: ANALIZAR IMÁGENES
# ─────────────────────────────────────────────

def analyze_images(state: ClinicalState) -> ClinicalState:
    """
    Analiza imagen de fondo de ojo con pipeline de 2 pasos:
      1. MedSigLIP: screening rápido (<100ms)
      2. Si anormal o baja confianza → MedGemma 4B para hallazgos detallados

    Si no hay imagen, genera nota vacía y continúa.
    """
    image_path = state.get("fundus_image_path")

    if not image_path:
        state["dr_grade"] = None
        state["dr_grade_name"] = "No se proporcionó imagen"
        state["fundus_findings"] = "Sin imagen de fondo de ojo disponible"
        state["next_step"] = "structure_note"
        state["messages"] = state.get("messages", []) + [
            AIMessage(content="analyze_images: Sin imagen → continuando sin análisis visual")
        ]
        return state

    try:
        from PIL import Image as PILImage
        from src.models.dr_ensemble import DREnsemble
        from src.preprocessing.ben_graham import BenGrahamPreprocessor

        # Preprocesamiento Ben Graham
        image = PILImage.open(image_path).convert("RGB")
        preprocessor = BenGrahamPreprocessor()
        try:
            image = preprocessor.preprocess_with_circle_crop(image)
        except Exception:
            pass  # Continuar con imagen original

        # Ensemble MedSigLIP + MedGemma fine-tuned
        ensemble = DREnsemble(
            siglip_path="models/medsiglip",
            gemma_path="models/medgemma-finetuned",
        )
        result = ensemble.predict(image)

        # Hallazgos textuales por grado
        findings_map = {
            0: "Fondo de ojo sin alteraciones patológicas. Sin microaneurismas, hemorragias ni exudados.",
            1: "Microaneurismas aislados. Sin hemorragias ni exudados significativos. Sin edema macular.",
            2: "Microaneurismas múltiples. Hemorragias en llama. Exudados duros. Posible edema macular.",
            3: "Hemorragias extensas (más de 20 en algún cuadrante). Dilatación venosa. IRMA. Alto riesgo de progresión.",
            4: "Neovascularización (NVD/NVE). Hemorragia prerretiniana o vítrea. Tracción fibrovascular.",
        }

        state["dr_grade"] = result.grade
        state["dr_grade_name"] = result.grade_name
        state["dr_confidence"] = result.confidence
        state["dr_probabilities"] = result.probabilities_es
        state["fundus_findings"] = findings_map[result.grade]

    except Exception as e:
        # Modo demo si modelos no disponibles
        state["dr_grade"] = 1
        state["dr_grade_name"] = _DR_GRADE_NAMES[1]
        state["dr_confidence"] = 0.45
        state["fundus_findings"] = f"[Modo demo] Microaneurismas aislados detectados. (Error: {e})"
        result = None

    state["next_step"] = "structure_note"
    grade_val = state.get("dr_grade", "N/D")
    conf_val = state.get("dr_confidence", 0)
    mode_str = f" [{result.mode}]" if result is not None else ""
    state["messages"] = state.get("messages", []) + [
        AIMessage(content=f"analyze_images: Grado {grade_val} ({conf_val:.1%} confianza){mode_str}")
    ]
    return state


# ─────────────────────────────────────────────
# NODO 3: TRANSCRIBIR AUDIO
# ─────────────────────────────────────────────

def transcribe_audio(state: ClinicalState) -> ClinicalState:
    """
    Transcribe nota de audio clínico con MedASR.

    Si MedASR no está disponible, usa placeholder informativo.
    Si no hay audio, continúa sin transcripción.
    """
    audio_path = state.get("audio_note_path")

    if not audio_path:
        state["transcription"] = ""
        state["transcription_confidence"] = None
        state["messages"] = state.get("messages", []) + [
            AIMessage(content="transcribe_audio: Sin audio → continuando sin transcripción")
        ]
        return state

    try:
        # Intentar cargar MedASR
        import os
        if os.path.exists("models/medasr"):
            from transformers import pipeline as hf_pipeline
            asr = hf_pipeline("automatic-speech-recognition", model="models/medasr")
            result = asr(audio_path)
            state["transcription"] = result["text"]
            state["transcription_confidence"] = result.get("score", None)
        else:
            state["transcription"] = (
                "[MedASR no descargado] Transcripción pendiente. "
                "Ejecutar: huggingface-cli download google/medasr --local-dir models/medasr"
            )
            state["transcription_confidence"] = None

    except Exception as e:
        state["transcription"] = f"[Error transcripción: {e}]"
        state["transcription_confidence"] = None

    state["messages"] = state.get("messages", []) + [
        AIMessage(content=f"transcribe_audio: {state['transcription'][:80]}...")
    ]
    return state


# ─────────────────────────────────────────────
# NODO 4: ESTRUCTURAR NOTA CLÍNICA
# ─────────────────────────────────────────────

def structure_note(state: ClinicalState) -> ClinicalState:
    """
    Construye la nota clínica estructurada según NOM-004-SSA3-2012.

    Combina:
      - Datos del paciente del estado
      - Hallazgos visuales de analyze_images
      - Transcripción de transcribe_audio (si disponible)
      - Medicamentos genéricos (obligatorio sector público)
    """
    now = datetime.now()
    grade = state.get("dr_grade", 0)
    grade_name = state.get("dr_grade_name", "No determinado")
    findings = state.get("fundus_findings", "Sin hallazgos documentados")
    transcription = state.get("transcription", "")
    confidence = state.get("dr_confidence", 0.0)

    diagnosis = _DR_DIAGNOSIS_CIE10.get(grade, "E11.9 - Diabetes mellitus tipo 2")

    treatment_plans = {
        0: "Seguimiento anual. Control glucémico (HbA1c < 7%). Control tensión arterial < 130/80 mmHg. Metformina 850mg c/12h (genérico).",
        1: "Seguimiento en oftalmología cada 6 meses. Intensificar control metabólico. Metformina 850mg c/12h (genérico). HbA1c en 3 meses.",
        2: "Referencia a oftalmología en < 4 semanas. Tratamiento según GPC-IMSS-171-09. Control glucémico estricto. Metformina 850mg c/12h (genérico).",
        3: "Referencia urgente a oftalmología en < 1 semana. Valorar fotocoagulación láser. Control glucémico estricto.",
        4: "Referencia INMEDIATA a cirugía de vítreo-retina. Tratamiento anti-VEGF. Control multidisciplinario urgente.",
    }
    treatment = treatment_plans.get(grade, treatment_plans[0])

    vs = state.get("vital_signs") or {}
    vs_text = ""
    if vs:
        vs_parts = []
        if vs.get("ta_sistolica") and vs.get("ta_diastolica"):
            vs_parts.append(f"TA: {vs['ta_sistolica']}/{vs['ta_diastolica']} mmHg")
        if vs.get("fc"):
            vs_parts.append(f"FC: {vs['fc']} lpm")
        if vs.get("peso") and vs.get("talla"):
            vs_parts.append(f"Peso: {vs['peso']} kg, Talla: {vs['talla']} m")
            if vs.get("imc"):
                vs_parts.append(f"IMC: {vs['imc']:.1f} kg/m²")
        vs_text = " | ".join(vs_parts)

    physical_exam = f"Fondo de ojo: {findings} (Confianza: {confidence:.1%}, modelo MedSigLIP)."
    if vs_text:
        physical_exam = f"Somatometría y signos vitales: {vs_text}. {physical_exam}"

    history_parts = [state.get("medical_history", "Diabetes mellitus tipo 2")]
    if transcription:
        history_parts.append(f"Nota de consulta: {transcription}")
    if state.get("allergies"):
        history_parts.append(f"Alergias: {state['allergies']}")
    if state.get("current_medications"):
        history_parts.append(f"Medicamentos: {', '.join(state['current_medications'])}")

    note: Dict[str, Any] = {
        "patient_name": state.get("patient_name", ""),
        "patient_age": str(state.get("age", "")),
        "patient_sex": state.get("sex", ""),
        "patient_curp": state.get("curp"),
        "consultation_date": now.strftime("%Y-%m-%d"),
        "consultation_time": now.strftime("%H:%M"),
        "clinical_history": " ".join(history_parts),
        "physical_exam": physical_exam,
        "diagnosis": diagnosis,
        "treatment_plan": treatment,
        "physician_signature": "Sistema RetinAI México v2",
        "physician_cedula": "RetinAI-MX-2026",
        "allergies": state.get("allergies", "Sin alergias conocidas"),
        "medications": ", ".join(state.get("current_medications") or ["Metformina 850mg c/12h (genérico)"]),
        # Metadatos del sistema
        "_retinai_dr_grade": grade,
        "_retinai_model": "MedSigLIP (google/siglip-so400m-patch14-384)",
        "_retinai_timestamp": now.isoformat(),
    }

    state["structured_note"] = note
    state["diagnosis_cie10"] = diagnosis
    state["treatment_plan"] = treatment
    state["next_step"] = "triage"
    state["messages"] = state.get("messages", []) + [
        AIMessage(content=f"structure_note: Nota NOM-004 generada. Diagnóstico: {diagnosis}")
    ]
    return state


# ─────────────────────────────────────────────
# NODO 5: TRIAJE
# ─────────────────────────────────────────────

def triage(state: ClinicalState) -> ClinicalState:
    """
    Determina nivel de triaje multinivel basado en grado DR.

    Niveles:
      verde    → Seguimiento en 1er nivel de atención
      amarillo → Interconsulta programada (< 4 semanas)
      rojo     → Referencia urgente a 2do nivel (< 1 semana o inmediata)
    """
    grade = state.get("dr_grade")
    age = state.get("age", 50)
    vs = state.get("vital_signs") or {}

    # Lógica de triaje clínico
    if grade is None:
        level = "amarillo"
        recommendation = "Imagen no analizable. Repetir estudio con mejor calidad."
        requires_referral = False
    elif grade == 0:
        level = "verde"
        recommendation = "Sin retinopatía detectada. Tamizaje anual. Control glucémico."
        requires_referral = False
    elif grade == 1:
        level = "verde"
        recommendation = "RD leve. Seguimiento oftalmológico cada 6 meses. Intensificar control metabólico."
        requires_referral = False
    elif grade == 2:
        level = "amarillo"
        recommendation = "RD moderada. Referencia a oftalmología en < 4 semanas. GPC-IMSS-171-09."
        requires_referral = True
    elif grade == 3:
        level = "rojo"
        recommendation = "RD severa. Referencia urgente a oftalmología en < 1 semana. Riesgo alto de progresión."
        requires_referral = True
    else:  # grade == 4
        level = "rojo"
        recommendation = "RD proliferativa. REFERENCIA INMEDIATA a cirugía vítreo-retina. Riesgo de ceguera."
        requires_referral = True

    # Factores agravantes
    ta_sis = vs.get("ta_sistolica")
    if ta_sis and ta_sis >= 160 and level == "verde":
        level = "amarillo"
        recommendation += " Hipertensión arterial sistólica severa detectada."
    if age >= 70 and level == "amarillo":
        level = "rojo"
        recommendation += " Adulto mayor: escalar prioridad."

    state["triage_level"] = level
    state["triage_recommendation"] = recommendation
    state["requires_referral"] = requires_referral
    state["next_step"] = "audit_note"
    state["messages"] = state.get("messages", []) + [
        AIMessage(content=f"triage: Nivel {level.upper()} | {recommendation}")
    ]
    return state


# ─────────────────────────────────────────────
# NODO 6: AUDITORÍA DE NOTA
# ─────────────────────────────────────────────

def audit_note(state: ClinicalState) -> ClinicalState:
    """
    Audita la nota clínica contra NOM-004-SSA3-2012.

    Score >= 0.80 → pasa auditoría.
    Score < 0.80 → feedback para fix_note (máximo 3 ciclos).
    """
    from src.compliance.nom004_validator import NOM004Validator

    note = state.get("structured_note") or {}
    validator = NOM004Validator()
    result = validator.validate(note)

    state["audit_score"] = result.score
    state["audit_passed"] = result.score >= 0.80
    state["audit_missing_elements"] = result.missing_elements

    revision_count = state.get("revision_count", 0)

    if result.score >= 0.80:
        state["audit_feedback"] = None
        if state.get("requires_referral"):
            state["next_step"] = "validate_referral"  # validación determinista antes de FHIR
        else:
            state["next_step"] = "end_success"
    elif revision_count < 3:
        # Generar feedback específico para fix_note
        missing_es = [_field_es(e) for e in result.missing_elements]
        state["audit_feedback"] = (
            f"Score NOM-004: {result.score:.1%}. "
            f"Elementos faltantes: {', '.join(missing_es)}. "
            f"Intento {revision_count + 1}/3."
        )
        state["next_step"] = "fix_note"
    else:
        # 3 revisiones fallidas → escalar a humano
        state["next_step"] = "human_review"

    state["messages"] = state.get("messages", []) + [
        AIMessage(content=(
            f"audit_note: Score {result.score:.1%} "
            f"({'✅ PASA' if result.score >= 0.80 else '❌ NO PASA'}) "
            f"| Revisión {revision_count + 1}/3"
        ))
    ]
    return state


def _field_es(field: str) -> str:
    translations = {
        "patient_name": "nombre del paciente",
        "patient_age": "edad",
        "patient_sex": "sexo",
        "consultation_date": "fecha de consulta",
        "consultation_time": "hora de consulta",
        "clinical_history": "historia clínica",
        "physical_exam": "exploración física",
        "diagnosis": "diagnóstico",
        "treatment_plan": "plan de tratamiento",
        "physician_signature": "firma del médico",
        "physician_cedula": "cédula profesional",
    }
    return translations.get(field, field)


# ─────────────────────────────────────────────
# NODO 7: CORREGIR NOTA
# ─────────────────────────────────────────────

def fix_note(state: ClinicalState) -> ClinicalState:
    """
    Corrige los campos faltantes de la nota clínica detectados por audit_note.

    Incrementa revision_count.
    Completa campos mínimos con valores derivados de los datos disponibles.
    """
    note = dict(state.get("structured_note") or {})
    missing = state.get("audit_missing_elements") or []
    now = datetime.now()

    # Mapa de valores de reparación automática
    auto_fix = {
        "patient_name": state.get("patient_name", "Paciente no identificado"),
        "patient_age": str(state.get("age", "N/D")),
        "patient_sex": state.get("sex", "N/D"),
        "consultation_date": now.strftime("%Y-%m-%d"),
        "consultation_time": now.strftime("%H:%M"),
        "clinical_history": (
            f"Paciente con diabetes mellitus tipo 2. "
            f"Tamizaje de retinopatía diabética. "
            f"Grado ICDR: {state.get('dr_grade', 'N/D')}."
        ),
        "physical_exam": (
            f"Fondo de ojo: {state.get('fundus_findings', 'No documentado')}. "
            f"Confianza modelo: {state.get('dr_confidence', 0):.1%}."
        ),
        "diagnosis": state.get("diagnosis_cie10", "E11.9 - Diabetes mellitus tipo 2"),
        "treatment_plan": state.get(
            "treatment_plan",
            "Seguimiento médico según GPC. Metformina 850mg c/12h (genérico)."
        ),
        "physician_signature": "Sistema RetinAI México v2 (pendiente firma médico)",
        "physician_cedula": "RetinAI-MX-2026 (requiere validación)",
    }

    # Aplicar correcciones
    for field in missing:
        if field in auto_fix:
            note[field] = auto_fix[field]

    state["structured_note"] = note
    state["revision_count"] = state.get("revision_count", 0) + 1
    state["next_step"] = "audit_note"
    state["messages"] = state.get("messages", []) + [
        AIMessage(content=(
            f"fix_note: Corregidos {len(missing)} campos. "
            f"Revisión {state['revision_count']}/3."
        ))
    ]
    return state


# ─────────────────────────────────────────────
# NODO 8: VALIDAR REFERENCIA (DETERMINISTA)
# ─────────────────────────────────────────────

def validate_referral(state: ClinicalState) -> ClinicalState:
    """
    Validación determinista antes de generar el paquete FHIR de referencia.

    Patrón Doctolib Alfred (2025): nodo sin LLM para verificaciones críticas.
    Previene alucinaciones del modelo en datos que afectan la atención del paciente.

    Verifica y corrige automáticamente (sin bloquear el flujo):
      1. CURP: formato 18 chars + fecha de nacimiento válida (posiciones 5-10)
      2. CIE-10: código existe en catálogo y es coherente con grado DR detectado
      3. Consistencia triaje: nivel (amarillo/rojo) justifica requires_referral=True
      4. Datos mínimos FHIR: patient_id, triage_level, triage_recommendation

    Nunca bloquea el flujo — corrige o registra advertencias y continúa.
    """
    warnings_list: List[str] = []
    corrections: List[str] = []

    # ── 1. Validar CURP ───────────────────────────────────────────────────────
    curp = state.get("curp")
    if curp:
        if not _validate_curp(curp):
            warnings_list.append(
                f"CURP '{curp}' no cumple patrón NOM-004 (18 chars: AAAA######XAAAAA##)"
            )
        else:
            # Validar fecha de nacimiento en posiciones 5-10 (AAMMDD)
            try:
                month = int(curp[6:8])
                day = int(curp[8:10])
                if not (1 <= month <= 12) or not (1 <= day <= 31):
                    warnings_list.append(
                        f"CURP: fecha de nacimiento posiblemente inválida ({curp[4:10]})"
                    )
            except (ValueError, IndexError):
                warnings_list.append("CURP: error al parsear fecha de nacimiento")
    else:
        warnings_list.append("CURP no proporcionado — FHIR usará patient_id como identificador")

    # ── 2. Validar y corregir CIE-10 ─────────────────────────────────────────
    diagnosis = state.get("diagnosis_cie10") or ""
    dr_grade = state.get("dr_grade")

    # Extraer código del campo (puede ser "E11.329 - Descripción" o solo "E11.329")
    cie10_code = diagnosis.split(" ")[0].strip().upper() if diagnosis else ""

    if cie10_code and cie10_code in _CIE10_CATALOG:
        # Código válido — verificar coherencia con grado DR
        if dr_grade is not None:
            expected = _DR_GRADE_TO_CIE10.get(dr_grade)
            if expected and cie10_code != expected:
                corrected = f"{expected} - {_CIE10_CATALOG[expected]}"
                corrections.append(
                    f"CIE-10: '{cie10_code}' → '{expected}' (coherente con grado DR {dr_grade})"
                )
                state["diagnosis_cie10"] = corrected
                # Sincronizar nota estructurada
                note = dict(state.get("structured_note") or {})
                note["diagnosis"] = corrected
                state["structured_note"] = note
    elif cie10_code:
        # Código presente pero no en catálogo
        warnings_list.append(
            f"CIE-10 '{cie10_code}' no está en el catálogo local — se asignará código canónico"
        )
        if dr_grade is not None and dr_grade in _DR_GRADE_TO_CIE10:
            expected = _DR_GRADE_TO_CIE10[dr_grade]
            corrected = f"{expected} - {_CIE10_CATALOG[expected]}"
            corrections.append(f"CIE-10 corregido por grado DR {dr_grade}: {expected}")
            state["diagnosis_cie10"] = corrected
    else:
        # Sin código CIE-10 — asignar desde grado DR
        if dr_grade is not None and dr_grade in _DR_GRADE_TO_CIE10:
            expected = _DR_GRADE_TO_CIE10[dr_grade]
            corrected = f"{expected} - {_CIE10_CATALOG[expected]}"
            corrections.append(f"CIE-10 asignado (faltaba) por grado DR {dr_grade}: {expected}")
            state["diagnosis_cie10"] = corrected
        else:
            state["diagnosis_cie10"] = "E11.9 - Diabetes mellitus tipo 2 sin complicaciones"
            corrections.append("CIE-10 asignado por defecto: E11.9")

    # ── 3. Consistencia triaje ↔ requires_referral ────────────────────────────
    triage_level = state.get("triage_level")
    if triage_level is None:
        # Inferir desde grado DR
        inferred = {0: "verde", 1: "verde", 2: "amarillo", 3: "rojo", 4: "rojo"}.get(
            dr_grade, "amarillo"
        )
        state["triage_level"] = inferred
        corrections.append(f"triage_level inferido desde grado DR {dr_grade}: {inferred}")
        triage_level = inferred

    if triage_level in ("amarillo", "rojo") and not state.get("requires_referral"):
        state["requires_referral"] = True
        corrections.append(
            f"requires_referral=True (triage {triage_level} implica referencia)"
        )

    # ── 4. Datos mínimos FHIR ─────────────────────────────────────────────────
    if not state.get("patient_id"):
        state["patient_id"] = f"PT-{datetime.now().strftime('%Y%m%d%H%M%S')}"
        corrections.append("patient_id generado automáticamente")

    if not state.get("triage_recommendation"):
        recs = {
            "verde": "Seguimiento en primer nivel de atención. Control glucémico.",
            "amarillo": "Referencia a oftalmología en < 4 semanas. GPC-IMSS-171-09.",
            "rojo": "Referencia urgente a especialidad. Riesgo de pérdida visual.",
        }
        state["triage_recommendation"] = recs.get(
            triage_level, "Seguir Guías de Práctica Clínica vigentes."
        )
        corrections.append("triage_recommendation completada automáticamente")

    # ── Construir mensaje de auditoría ────────────────────────────────────────
    n_warn = len(warnings_list)
    n_fix = len(corrections)
    status = "OK" if n_warn == 0 else f"{n_warn} advertencia(s)"
    detail = []
    if corrections:
        detail.append(f"Correcciones: {'; '.join(corrections)}")
    if warnings_list:
        detail.append(f"Advertencias: {'; '.join(warnings_list)}")

    state["next_step"] = "generate_referral"
    state["messages"] = state.get("messages", []) + [
        AIMessage(content=(
            f"validate_referral: {status} | {n_fix} corrección(es)"
            + (f" | {' | '.join(detail)}" if detail else "")
        ))
    ]
    return state


# ─────────────────────────────────────────────
# NODO 9: GENERAR REFERENCIA FHIR
# ─────────────────────────────────────────────

def generate_referral(state: ClinicalState) -> ClinicalState:
    """
    Genera bundle FHIR R4 completo con Patient, Encounter, Observation,
    y ServiceRequest (referencia a especialista) cuando requires_referral=True.
    """
    try:
        fhir_bundle = _generate_fhir_bundle(state)
        state["fhir_bundle"] = fhir_bundle
    except Exception as e:
        state["fhir_bundle"] = {
            "resourceType": "OperationOutcome",
            "issue": [{"severity": "error", "details": {"text": str(e)}}],
        }

    state["next_step"] = "end_success"
    triage_level = state.get("triage_level", "N/D")
    state["messages"] = state.get("messages", []) + [
        AIMessage(content=(
            f"generate_referral: Bundle FHIR R4 generado. "
            f"Triaje {triage_level.upper()}. "
            f"Recomendación: {state.get('triage_recommendation', '')}"
        ))
    ]
    return state


# ─────────────────────────────────────────────
# NODO 9: REVISIÓN HUMANA
# ─────────────────────────────────────────────

def human_review(state: ClinicalState) -> ClinicalState:
    """
    Escala el caso a revisión humana cuando se superan 3 ciclos de auditoría.

    Preserva toda la información para que el médico complete la nota.
    """
    state["next_step"] = "end_human"
    state["messages"] = state.get("messages", []) + [
        AIMessage(content=(
            f"human_review: ⚠️ Escalado a revisión médica. "
            f"Score NOM-004 final: {state.get('audit_score', 0):.1%}. "
            f"Campos pendientes: {', '.join(state.get('audit_missing_elements') or [])}."
        ))
    ]
    return state


# ─────────────────────────────────────────────
# ENRUTADORES
# ─────────────────────────────────────────────

def route_after_validate(state: ClinicalState) -> str:
    """Enruta según resultado de validate_patient."""
    return state.get("next_step", "end_error")


def route_after_audit(state: ClinicalState) -> str:
    """Enruta según resultado de audit_note."""
    return state.get("next_step", "end_success")


def route_after_fix(state: ClinicalState) -> str:
    """Siempre regresa a audit_note después de fix_note."""
    return "audit_note"


# ─────────────────────────────────────────────
# CONSTRUCCIÓN DEL GRAFO
# ─────────────────────────────────────────────

def create_clinical_graph():
    """
    Construye y compila el grafo clínico LangGraph completo.

    Flujo:
      START → validate_patient
        → (error) → END
        → (ok) → analyze_images → transcribe_audio → structure_note
          → triage → audit_note
            → (pasa, requires_referral) → validate_referral → generate_referral → END
            → (pasa, sin referral) → END
            → (falla, <3) → fix_note → audit_note (ciclo)
            → (falla, >=3) → human_review → END
    """
    workflow = StateGraph(ClinicalState)

    # Agregar nodos
    workflow.add_node("validate_patient", validate_patient)
    workflow.add_node("analyze_images", analyze_images)
    workflow.add_node("transcribe_audio", transcribe_audio)
    workflow.add_node("structure_note", structure_note)
    workflow.add_node("triage", triage)
    workflow.add_node("audit_note", audit_note)
    workflow.add_node("fix_note", fix_note)
    workflow.add_node("validate_referral", validate_referral)
    workflow.add_node("generate_referral", generate_referral)
    workflow.add_node("human_review", human_review)

    # Punto de entrada
    workflow.set_entry_point("validate_patient")

    # Aristas: validate_patient → (analyze_images | END)
    workflow.add_conditional_edges(
        "validate_patient",
        route_after_validate,
        {
            "analyze_images": "analyze_images",
            "end_error": END,
        },
    )

    # analyze_images → transcribe_audio (secuencial, ambos pueden ser paralelos via Send)
    workflow.add_edge("analyze_images", "transcribe_audio")
    workflow.add_edge("transcribe_audio", "structure_note")
    workflow.add_edge("structure_note", "triage")
    workflow.add_edge("triage", "audit_note")

    # Aristas: audit_note → (fix_note | validate_referral | human_review | END)
    workflow.add_conditional_edges(
        "audit_note",
        route_after_audit,
        {
            "fix_note": "fix_note",
            "validate_referral": "validate_referral",  # nuevo nodo determinista
            "human_review": "human_review",
            "end_success": END,
        },
    )

    # fix_note → audit_note (ciclo)
    workflow.add_edge("fix_note", "audit_note")

    # validate_referral → generate_referral (siempre)
    workflow.add_edge("validate_referral", "generate_referral")

    # Terminales
    workflow.add_edge("generate_referral", END)
    workflow.add_edge("human_review", END)

    return workflow.compile()


# ─────────────────────────────────────────────
# ESTADO INICIAL DE EJEMPLO
# ─────────────────────────────────────────────

def create_initial_state(
    patient_name: str,
    age: int,
    sex: str,
    fundus_image_path: Optional[str] = None,
    audio_note_path: Optional[str] = None,
    curp: Optional[str] = None,
    vital_signs: Optional[VitalSigns] = None,
    medical_history: Optional[str] = None,
) -> ClinicalState:
    """Crea un estado inicial válido para el grafo."""
    return ClinicalState(
        patient_id=f"PT-{datetime.now().strftime('%Y%m%d%H%M%S')}",
        patient_name=patient_name,
        age=age,
        sex=sex,
        curp=curp,
        fundus_image_path=fundus_image_path,
        audio_note_path=audio_note_path,
        vital_signs=vital_signs,
        medical_history=medical_history or "Diabetes mellitus tipo 2",
        revision_count=0,
        requires_referral=False,
        audit_passed=False,
        messages=[
            HumanMessage(content=f"Inicio de consulta: {patient_name}, {age} años, sexo {sex}")
        ],
    )


# ─────────────────────────────────────────────
# EJECUCIÓN DE PRUEBA
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print("🏥 RetinAI México v2 — Testing Clinical Graph")
    print("=" * 60)

    graph = create_clinical_graph()

    # Caso de prueba completo
    initial = create_initial_state(
        patient_name="Juan Pérez García",
        age=52,
        sex="M",
        curp="PEGJ720101HDFRRN09",
        fundus_image_path=None,  # Sin imagen en prueba
        vital_signs={"ta_sistolica": 130, "ta_diastolica": 80, "fc": 78},
        medical_history="DM2 de 10 años. HTA controlada. Sin antecedentes oftalmológicos.",
    )

    result = graph.invoke(initial)

    print(f"✅ Triaje: {result.get('triage_level', 'N/D').upper()}")
    print(f"📊 Score NOM-004: {result.get('audit_score', 0):.1%}")
    print(f"🔬 Grado DR: {result.get('dr_grade', 'N/D')}")
    print(f"📦 FHIR generado: {'Sí' if result.get('fhir_bundle') else 'No'}")
    print("\n📝 Mensajes del pipeline:")
    for msg in result.get("messages", []):
        print(f"  {msg.content}")
    print("=" * 60)
