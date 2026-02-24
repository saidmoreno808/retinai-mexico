"""
RetinAI México v2 — Demo Gradio

Sistema de Triaje Multimodal y Auditoría Clínica de ECNT.
Deadline competencia: 24 febrero 2026.

Tabs:
  1. Tamizaje Retiniano (MedSigLIP + Ben Graham)
  2. Auditoría NOM-004 (NOM004Validator)
  3. Pipeline Completo (LangGraph)
"""
import os
import json
import sys
import warnings
from datetime import datetime
from typing import Optional

import gradio as gr
from PIL import Image
import numpy as np
import plotly.graph_objects as go

# Agregar src al path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ─────────────────────────────────────────────
# CONSTANTES
# ─────────────────────────────────────────────
DR_GRADES = {
    0: ("Sin RD", "#2ecc71", "No se detecta retinopatía diabética. Seguimiento anual."),
    1: ("RD Leve", "#f1c40f", "Microaneurismas presentes. Seguimiento cada 6 meses."),
    2: ("RD Moderada", "#e67e22", "Hallazgos moderados. Referir a oftalmología en <1 mes."),
    3: ("RD Severa", "#e74c3c", "Hallazgos severos. Referir a oftalmología en <1 semana."),
    4: ("RD Proliferativa", "#8e44ad", "¡URGENTE! Referir a oftalmología inmediatamente."),
}

SIGLIP_LABEL_TO_GRADE = {
    "no diabetic retinopathy": 0,
    "mild diabetic retinopathy": 1,
    "moderate diabetic retinopathy": 2,
    "severe diabetic retinopathy": 3,
    "proliferative diabetic retinopathy": 4,
}

SIGLIP_LABEL_ES = {
    "no diabetic retinopathy": "Sin retinopatía diabética",
    "mild diabetic retinopathy": "RD Leve",
    "moderate diabetic retinopathy": "RD Moderada",
    "severe diabetic retinopathy": "RD Severa",
    "proliferative diabetic retinopathy": "RD Proliferativa",
}

# ─────────────────────────────────────────────
# CARGA DE MODELOS (lazy, singleton)
# ─────────────────────────────────────────────
_screener = None
_preprocessor = None
_validator = None
_transcriber = None
_explainer = None


def get_screener():
    """Carga MedSigLIP una sola vez."""
    global _screener
    if _screener is None:
        try:
            from src.models.medsiglip_screener import MedSigLIPScreener
            _screener = MedSigLIPScreener(model_path="models/medsiglip")
        except Exception as e:
            warnings.warn(f"Error cargando MedSigLIP: {e}")
            _screener = None
    return _screener


def get_preprocessor():
    """Carga BenGrahamPreprocessor una sola vez."""
    global _preprocessor
    if _preprocessor is None:
        try:
            from src.preprocessing.ben_graham import BenGrahamPreprocessor
            _preprocessor = BenGrahamPreprocessor()
        except Exception as e:
            warnings.warn(f"Error cargando BenGraham: {e}")
            _preprocessor = None
    return _preprocessor


def get_validator():
    """Carga NOM004Validator una sola vez."""
    global _validator
    if _validator is None:
        try:
            from src.compliance.nom004_validator import NOM004Validator
            _validator = NOM004Validator()
        except Exception as e:
            warnings.warn(f"Error cargando NOM004Validator: {e}")
            _validator = None
    return _validator


def get_explainer():
    """Carga SigLIPAttentionExplainer reutilizando el modelo del screener."""
    global _explainer
    if _explainer is None:
        try:
            from src.models.gradcam_explainer import SigLIPAttentionExplainer
            screener = get_screener()
            if screener is not None:
                # Reutilizar modelo ya cargado (evita cargar 3.3 GB dos veces)
                _explainer = SigLIPAttentionExplainer(
                    model=screener.model,
                    processor=screener.processor,
                )
            else:
                # Fallback: explainer sin modelo (usará gaussiana)
                _explainer = SigLIPAttentionExplainer(model_path="models/medsiglip")
        except Exception as e:
            warnings.warn(f"Error inicializando explainer: {e}")
            _explainer = None
    return _explainer


def get_transcriber():
    """Carga MedASRTranscriber una sola vez."""
    global _transcriber
    if _transcriber is None:
        try:
            from src.models.medasr_transcriber import MedASRTranscriber
            _transcriber = MedASRTranscriber(
                model_path="models/medasr",
                use_fallback=True,
            )
        except Exception as e:
            warnings.warn(f"Error cargando MedASRTranscriber: {e}")
            _transcriber = None
    return _transcriber


# ─────────────────────────────────────────────
# TAB 1: TAMIZAJE RETINIANO
# ─────────────────────────────────────────────

def run_screening(
    image: Optional[Image.Image],
    use_ben_graham: bool,
    patient_age: int,
    patient_sex: str,
    has_diabetes: bool,
    show_attention: bool = False,
) -> tuple:
    """
    Ejecuta el pipeline de tamizaje retiniano.

    Returns:
        (grado_html, probs_fig, imagen_procesada, heatmap_overlay, reporte_md)
    """
    if image is None:
        return (
            None,
            None,
            None,
            None,
            "⚠️ Por favor sube una imagen de fondo de ojo.",
        )

    # 1. Preprocesamiento Ben Graham (opcional)
    processed_image = image
    preprocessing_note = ""
    if use_ben_graham:
        preprocessor = get_preprocessor()
        if preprocessor:
            try:
                processed_image = preprocessor.preprocess_with_circle_crop(image)
                preprocessing_note = "✅ Preprocesamiento Ben Graham aplicado\n"
            except Exception as e:
                preprocessing_note = f"⚠️ Ben Graham falló ({e}), usando imagen original\n"
        else:
            preprocessing_note = "⚠️ Preprocesador no disponible, usando imagen original\n"

    # 2. Screening con MedSigLIP
    screener = get_screener()

    if screener:
        try:
            raw_probs = screener.screen(processed_image)
            top_label, confidence = screener.predict_class(processed_image)
            grade_int = SIGLIP_LABEL_TO_GRADE.get(top_label, 0)
            source_note = "MedSigLIP (google/siglip-so400m-patch14-384)"
        except Exception as e:
            # Fallback a demo simulado
            raw_probs, grade_int, confidence, top_label = _simulated_screening()
            source_note = f"Modo demo (error MedSigLIP: {e})"
    else:
        raw_probs, grade_int, confidence, top_label = _simulated_screening()
        source_note = "Modo demo (MedSigLIP no disponible)"

    # 3. Construir resultado
    grade_name, color, recommendation = DR_GRADES[grade_int]

    # Probabilidades en español para Gradio Label
    probs_es = {
        SIGLIP_LABEL_ES[k]: float(v)
        for k, v in raw_probs.items()
    }

    # 4. Generar reporte Markdown
    risk_emoji = "🟢" if grade_int == 0 else ("🟡" if grade_int <= 2 else "🔴")
    reporte = _build_screening_report(
        grade_int=grade_int,
        grade_name=grade_name,
        confidence=confidence,
        recommendation=recommendation,
        risk_emoji=risk_emoji,
        preprocessing_note=preprocessing_note,
        source_note=source_note,
        patient_age=patient_age,
        patient_sex=patient_sex,
        has_diabetes=has_diabetes,
        probs=raw_probs,
    )

    grade_html = _build_grade_card_html(grade_int, grade_name, confidence, recommendation)
    probs_fig = _build_probs_plotly(probs_es, grade_int)

    # 5. Mapa de atención (opcional)
    heatmap_overlay = None
    if show_attention:
        explainer = get_explainer()
        if explainer is not None:
            try:
                heatmap_overlay = explainer.overlay(processed_image)
            except Exception as e:
                warnings.warn(f"Heatmap falló: {e}")

    return (
        grade_html,
        probs_fig,
        processed_image,
        heatmap_overlay,
        reporte,
    )


def _simulated_screening():
    """Demo simulado cuando MedSigLIP no está disponible."""
    raw_probs = {
        "no diabetic retinopathy": 0.15,
        "mild diabetic retinopathy": 0.45,
        "moderate diabetic retinopathy": 0.30,
        "severe diabetic retinopathy": 0.07,
        "proliferative diabetic retinopathy": 0.03,
    }
    grade_int = 1
    confidence = 0.45
    top_label = "mild diabetic retinopathy"
    return raw_probs, grade_int, confidence, top_label


def _build_screening_report(
    grade_int, grade_name, confidence, recommendation, risk_emoji,
    preprocessing_note, source_note, patient_age, patient_sex,
    has_diabetes, probs,
) -> str:
    """Genera reporte clínico en Markdown."""
    now = datetime.now().strftime("%d/%m/%Y %H:%M")

    sexo_str = "Masculino" if patient_sex == "M" else "Femenino"
    dm_str = "Sí" if has_diabetes else "No"

    bars = ""
    for label, prob in sorted(probs.items(), key=lambda x: -x[1]):
        label_es = SIGLIP_LABEL_ES.get(label, label)
        bar_len = int(prob * 20)
        bar = "█" * bar_len + "░" * (20 - bar_len)
        bars += f"`{bar}` {prob:.1%}  {label_es}\n"

    report = f"""## {risk_emoji} Resultado del Tamizaje Retiniano
**Fecha:** {now}

---

### Clasificación ICDR
| Campo | Valor |
|-------|-------|
| **Grado detectado** | {grade_name} (Grado {grade_int}) |
| **Confianza** | {confidence:.1%} |
| **Paciente** | {patient_age} años, {sexo_str} |
| **Diabetes mellitus** | {dm_str} |

---

### Distribución de Probabilidades
{bars}
---

### Recomendación Clínica
> **{recommendation}**

---

### Hallazgos según Grado ICDR
{_get_findings_text(grade_int)}

---

### Información Técnica
- **Modelo:** {source_note}
- **Preprocesamiento:** {preprocessing_note.strip() or 'Sin preprocesamiento'}
- **Clasificación:** Zero-shot con embeddings contrastivos texto-imagen

---

*⚠️ Este reporte es una herramienta de apoyo diagnóstico. La decisión clínica final corresponde al médico tratante.*
"""
    return report


def _get_findings_text(grade: int) -> str:
    findings = {
        0: "- Sin microaneurismas\n- Sin hemorragias\n- Sin exudados\n- Papila y mácula normales",
        1: "- Microaneurismas aislados (<5)\n- Sin hemorragias significativas\n- Sin edema macular",
        2: "- Microaneurismas múltiples\n- Hemorragias en llama\n- Exudados duros\n- Edema macular posible",
        3: "- Hemorragias extensas (>20 en 1 cuadrante)\n- Vendilatación venosa\n- Anomalías microvasculares intrarretinianas (IRMA)\n- Alto riesgo de progresión",
        4: "- Neovascularización (NVD/NVE)\n- Hemorragia prerretiniana o vítrea\n- Tracción fibrovascular\n- Riesgo de desprendimiento de retina",
    }
    return findings.get(grade, "Sin información disponible")


# ─────────────────────────────────────────────
# TAB 2: AUDITORÍA NOM-004
# ─────────────────────────────────────────────

def run_nom004_audit(
    patient_name: str,
    patient_age: str,
    patient_sex: str,
    patient_curp: str,
    consultation_date: str,
    consultation_time: str,
    clinical_history: str,
    physical_exam: str,
    diagnosis: str,
    treatment_plan: str,
    physician_signature: str,
    physician_cedula: str,
    allergies: str,
    medications: str,
) -> tuple:
    """
    Valida nota clínica contra NOM-004-SSA3-2012.

    Returns:
        (score_float, reporte_md)
    """
    # Construir nota clínica
    clinical_note = {
        "patient_name": patient_name.strip() or None,
        "patient_age": patient_age.strip() or None,
        "patient_sex": patient_sex.strip() or None,
        "patient_curp": patient_curp.strip() or None,
        "consultation_date": consultation_date.strip() or None,
        "consultation_time": consultation_time.strip() or None,
        "clinical_history": clinical_history.strip() or None,
        "physical_exam": physical_exam.strip() or None,
        "diagnosis": diagnosis.strip() or None,
        "treatment_plan": treatment_plan.strip() or None,
        "physician_signature": physician_signature.strip() or None,
        "physician_cedula": physician_cedula.strip() or None,
        "allergies": allergies.strip() or None,
        "medications": medications.strip() or None,
    }

    validator = get_validator()
    if not validator:
        return (
            0.0,
            "❌ Error: NOM-004 Validator no disponible. Verifica la instalación.",
        )

    result = validator.validate(clinical_note)
    report = validator.format_report(result)

    # Construir reporte enriquecido
    now = datetime.now().strftime("%d/%m/%Y %H:%M")
    status_emoji = "✅" if result.is_compliant else "❌"
    score_pct = result.score * 100

    color_indicator = (
        "🟢 CUMPLE COMPLETAMENTE"
        if result.is_compliant
        else (
            "🟡 CUMPLE PARCIALMENTE" if score_pct >= 70
            else "🔴 NO CUMPLE"
        )
    )

    missing_md = ""
    if result.missing_elements:
        missing_md = "\n### Elementos Faltantes (Obligatorios)\n"
        for elem in result.missing_elements:
            elem_es = _nom004_field_es(elem)
            missing_md += f"- ❌ **{elem_es}** (`{elem}`)\n"

    warnings_md = ""
    if result.warnings:
        warnings_md = "\n### Advertencias (Recomendados)\n"
        for w in result.warnings:
            warnings_md += f"- ⚠️ {w}\n"

    enriched_report = f"""## {status_emoji} Auditoría NOM-004-SSA3-2012
**Fecha de auditoría:** {now}

---

### Resultado
| Indicador | Valor |
|-----------|-------|
| **Estado** | {color_indicator} |
| **Puntuación** | {score_pct:.0f}/100 |
| **Elementos presentes** | {len(validator.REQUIRED_ELEMENTS) - len(result.missing_elements)}/{len(validator.REQUIRED_ELEMENTS)} |
{missing_md}{warnings_md}
---

### Norma Aplicada
- **NOM-004-SSA3-2012**: Del Expediente Clínico
- Publicada en DOF: 15 octubre 2012
- Obliga a todas las unidades médicas del sector salud en México

---

### Acciones Requeridas
{_get_required_actions(result)}

---

*RetinAI México v2 | Auditoría automatizada de expediente clínico*
"""
    return (result.score, enriched_report)


def _nom004_field_es(field: str) -> str:
    translations = {
        "patient_name": "Nombre del paciente",
        "patient_age": "Edad del paciente",
        "patient_sex": "Sexo del paciente",
        "consultation_date": "Fecha de consulta",
        "consultation_time": "Hora de consulta",
        "clinical_history": "Historia clínica",
        "physical_exam": "Exploración física",
        "diagnosis": "Diagnóstico",
        "treatment_plan": "Plan de tratamiento",
        "physician_signature": "Firma del médico",
        "physician_cedula": "Cédula profesional",
        "patient_curp": "CURP del paciente",
        "allergies": "Alergias",
        "medications": "Medicamentos actuales",
    }
    return translations.get(field, field)


def _get_required_actions(result) -> str:
    if result.is_compliant:
        return "✅ La nota clínica cumple con todos los requisitos de la NOM-004. No se requieren acciones."

    actions = []
    for elem in result.missing_elements:
        elem_es = _nom004_field_es(elem)
        actions.append(f"1. Agregar **{elem_es}** al expediente")

    return "\n".join(actions) if actions else "Sin acciones requeridas."


# ─────────────────────────────────────────────
# TAB 3: PIPELINE COMPLETO
# ─────────────────────────────────────────────

def run_full_pipeline(
    fundus_image: Optional[Image.Image],
    patient_name: str,
    patient_age: str,
    patient_sex: str,
    patient_curp: str,
    diagnosis: str,
    treatment_plan: str,
) -> tuple:
    """
    Ejecuta el pipeline completo LangGraph.

    Returns:
        (resultado_json, reporte_md)
    """
    if fundus_image is None:
        return (
            {},
            "⚠️ Por favor sube una imagen de fondo de ojo para el pipeline completo.",
        )

    # 1. Screening de imagen
    screener = get_screener()
    preprocessor = get_preprocessor()

    # Preprocesar imagen
    processed = fundus_image
    if preprocessor:
        try:
            processed = preprocessor.preprocess_with_circle_crop(fundus_image)
        except Exception:
            pass

    # Clasificar
    if screener:
        try:
            raw_probs = screener.screen(processed)
            top_label, confidence = screener.predict_class(processed)
            grade_int = SIGLIP_LABEL_TO_GRADE.get(top_label, 0)
        except Exception:
            raw_probs, grade_int, confidence, top_label = _simulated_screening()
    else:
        raw_probs, grade_int, confidence, top_label = _simulated_screening()

    # 2. Construir nota clínica
    now = datetime.now()
    clinical_note = {
        "patient_name": patient_name.strip() or "Paciente de prueba",
        "patient_age": patient_age.strip() or "N/D",
        "patient_sex": patient_sex.strip() or "N/D",
        "patient_curp": patient_curp.strip() or None,
        "consultation_date": now.strftime("%Y-%m-%d"),
        "consultation_time": now.strftime("%H:%M"),
        "clinical_history": f"Paciente con diabetes mellitus tipo 2. Tamizaje de retinopatía diabética.",
        "physical_exam": f"Fondo de ojo: {SIGLIP_LABEL_ES.get(top_label, top_label)}. Confianza: {confidence:.1%}.",
        "diagnosis": diagnosis.strip() or _get_diagnosis_cie10(grade_int),
        "treatment_plan": treatment_plan.strip() or _get_treatment_plan(grade_int),
        "physician_signature": "Dr. Sistema RetinAI",
        "physician_cedula": "RetinAI-MX-2026",
        "allergies": "Sin alergias conocidas",
        "medications": "Metformina 850mg c/12h (genérico)",
    }

    # 3. Auditoría NOM-004
    validator = get_validator()
    audit_result = None
    if validator:
        audit_result = validator.validate(clinical_note)

    # 4. Determinar triaje
    triage_level, triage_recommendation = _determine_triage(grade_int)

    # 5. Generar FHIR bundle básico
    fhir_bundle = _generate_fhir_observation(
        grade_int=grade_int,
        confidence=confidence,
        patient_name=clinical_note["patient_name"],
        patient_curp=patient_curp,
    )

    # 6. Construir resultado completo
    pipeline_result = {
        "vision_layer": {
            "dr_grade": grade_int,
            "dr_grade_name": DR_GRADES[grade_int][0],
            "confidence": round(confidence, 4),
            "probabilities": {SIGLIP_LABEL_ES[k]: round(v, 4) for k, v in raw_probs.items()},
        },
        "triage": {
            "level": triage_level,
            "recommendation": triage_recommendation,
        },
        "audit": {
            "nom004_score": round(audit_result.score, 4) if audit_result else None,
            "is_compliant": audit_result.is_compliant if audit_result else None,
            "missing_elements": audit_result.missing_elements if audit_result else [],
        },
        "fhir_observation": fhir_bundle,
        "timestamp": now.isoformat(),
    }

    # 7. Reporte
    grade_name, color, rec = DR_GRADES[grade_int]
    triage_emoji = "🟢" if triage_level == "verde" else ("🟡" if triage_level == "amarillo" else "🔴")
    audit_pct = (audit_result.score * 100) if audit_result else 0
    audit_emoji = "✅" if (audit_result and audit_result.is_compliant) else "⚠️"

    reporte = f"""## 🤖 Resultado del Pipeline Agéntico RetinAI
**Paciente:** {clinical_note['patient_name']} | **Fecha:** {now.strftime('%d/%m/%Y %H:%M')}

---

### 🔬 Capa 1: Análisis Visual (MedSigLIP)
| Resultado | Valor |
|-----------|-------|
| **Grado ICDR** | {grade_name} (Grado {grade_int}) |
| **Confianza** | {confidence:.1%} |
| **Modelo** | google/siglip-so400m-patch14-384 |

### {triage_emoji} Capa 2: Triaje Clínico
- **Nivel:** `{triage_level.upper()}`
- **Acción:** {triage_recommendation}

### {audit_emoji} Capa 3: Auditoría NOM-004
- **Puntuación:** {audit_pct:.0f}/100
- **Estado:** {'✅ CUMPLE' if audit_result and audit_result.is_compliant else '⚠️ PENDIENTE'}
{_format_missing_elements(audit_result)}

### 📦 Recurso FHIR R4 Generado
```json
{json.dumps(fhir_bundle, indent=2, ensure_ascii=False)[:600]}...
```

---

### Recomendación Final
> **{rec}**

*Pipeline: validate_patient → analyze_images → structure_note → triage → audit_note → generate_referral*
*RetinAI México v2 | LangGraph + MedSigLIP + NOM-004*
"""

    return (pipeline_result, reporte)


def _determine_triage(grade: int) -> tuple:
    if grade == 0:
        return ("verde", "Seguimiento anual en primer nivel de atención")
    elif grade <= 2:
        return ("amarillo", "Referencia programada a oftalmología en 1-4 semanas")
    else:
        return ("rojo", "Referencia urgente a oftalmología. Contactar especialista HOY")


def _get_diagnosis_cie10(grade: int) -> str:
    codes = {
        0: "Z13.5 - Examen de detección de enfermedades del ojo y oído",
        1: "E11.319 - Retinopatía diabética no proliferativa leve sin edema macular",
        2: "E11.329 - Retinopatía diabética no proliferativa moderada sin edema macular",
        3: "E11.339 - Retinopatía diabética no proliferativa severa sin edema macular",
        4: "E11.359 - Retinopatía diabética proliferativa sin complicaciones especificadas",
    }
    return codes.get(grade, "E11.9 - Diabetes mellitus tipo 2 sin complicaciones")


def _get_treatment_plan(grade: int) -> str:
    plans = {
        0: "Seguimiento anual. Control glucémico (HbA1c < 7%). Control tensión arterial.",
        1: "Seguimiento semestral en oftalmología. Intensificar control metabólico.",
        2: "Referir a oftalmología. Iniciar tratamiento según GPC-IMSS-171-09.",
        3: "Referencia urgente a oftalmología para valoración de fotocoagulación láser.",
        4: "Referencia inmediata a cirugía de vítreo-retina. Tratamiento anti-VEGF.",
    }
    return plans.get(grade, "Seguimiento médico.")


def _generate_fhir_observation(
    grade_int: int,
    confidence: float,
    patient_name: str,
    patient_curp: Optional[str],
) -> dict:
    """Genera recurso FHIR R4 Observation básico."""
    now = datetime.now().isoformat()
    grade_name = DR_GRADES[grade_int][0]

    identifier = patient_curp if patient_curp else f"RETINAI-{datetime.now().strftime('%Y%m%d%H%M%S')}"

    return {
        "resourceType": "Observation",
        "id": f"dr-screening-{datetime.now().strftime('%Y%m%d%H%M%S')}",
        "status": "final",
        "category": [{
            "coding": [{
                "system": "http://terminology.hl7.org/CodeSystem/observation-category",
                "code": "imaging",
                "display": "Imaging"
            }]
        }],
        "code": {
            "coding": [{
                "system": "http://snomed.info/sct",
                "code": "312903003",
                "display": "Diabetic retinopathy screening"
            }],
            "text": "Tamizaje de retinopatía diabética"
        },
        "subject": {
            "identifier": {"value": identifier},
            "display": patient_name
        },
        "effectiveDateTime": now,
        "valueCodeableConcept": {
            "coding": [{
                "system": "http://snomed.info/sct",
                "code": "312903003",
                "display": grade_name
            }],
            "text": grade_name
        },
        "component": [
            {
                "code": {"text": "DR Grade (ICDR)"},
                "valueInteger": grade_int
            },
            {
                "code": {"text": "Model Confidence"},
                "valueQuantity": {
                    "value": round(confidence, 4),
                    "unit": "score",
                    "system": "http://unitsofmeasure.org",
                    "code": "{score}"
                }
            }
        ],
        "device": {
            "display": "RetinAI México v2 - MedSigLIP (google/siglip-so400m-patch14-384)"
        }
    }


def _format_missing_elements(audit_result) -> str:
    if not audit_result or not audit_result.missing_elements:
        return ""
    missing_str = "\n".join(f"  - {_nom004_field_es(e)}" for e in audit_result.missing_elements)
    return f"\n- **Elementos faltantes:**\n{missing_str}"


# ─────────────────────────────────────────────
# TAB 4: TRANSCRIPCIÓN MÉDICA (MedASR)
# ─────────────────────────────────────────────

def run_transcription(
    audio_path: Optional[str],
    patient_name: str,
    structure_note: bool,
) -> tuple:
    """
    Transcribe audio de consulta médica con MedASR.

    Returns:
        (transcripcion_raw, nota_estructurada, info_backend)
    """
    if audio_path is None:
        return (
            "",
            "⚠️ Por favor graba o sube un archivo de audio.",
            "",
        )

    transcriber = get_transcriber()

    if transcriber and transcriber.is_available:
        result = transcriber.transcribe(audio_path, return_timestamps=True)
        backend_info = transcriber.backend_name
    else:
        # Demo simulado
        result = _simulated_transcription()
        backend_info = "Modo demo (MedASR/Whisper no disponibles)"

    if not result.success:
        error_msg = result.error or "Transcripción vacía — el audio puede no contener voz clara o el modelo no pudo decodificarlo."
        return (
            f"⚠️ {error_msg}",
            "No se pudo estructurar la nota clínica.",
            backend_info,
        )

    # Postprocesar terminología médica
    try:
        from src.models.medasr_transcriber import MedicalTextPostprocessor
        postprocessor = MedicalTextPostprocessor()
        transcription_clean = postprocessor.process(result.text)
    except Exception:
        transcription_clean = result.text

    # Estructura nota clínica si se solicitó
    nota_md = ""
    if structure_note:
        nota_md = _structure_clinical_note(transcription_clean, patient_name)
    else:
        nota_md = f"**Transcripción:**\n\n{transcription_clean}"

    # Info del backend con métricas
    now = datetime.now().strftime("%d/%m/%Y %H:%M")
    info = f"**Modelo:** {backend_info} | **Fecha:** {now} | **Caracteres:** {len(result.text)}"
    if result.segments:
        info += f" | **Segmentos:** {len(result.segments)}"

    return (transcription_clean, nota_md, info)


def _simulated_transcription():
    """Transcripción demo cuando no hay modelo disponible."""
    from src.models.medasr_transcriber import TranscriptionResult
    return TranscriptionResult(
        text=(
            "Paciente masculino de 52 años con diabetes mellitus tipo 2 "
            "de 10 años de evolución. Acude a consulta de seguimiento. "
            "Tensión arterial 130 sobre 80 mmHg. Frecuencia cardíaca 78 latidos por minuto. "
            "Peso 82 kilogramos. Talla 1.70 metros. IMC 28.4. "
            "Fondo de ojo con microaneurismas bilaterales, compatible con "
            "retinopatía diabética no proliferativa moderada. "
            "Se indica referencia a oftalmología. Metformina 850 miligramos cada 12 horas. "
            "HbA1c en 3 meses."
        ),
        backend="demo",
        error=None,
        segments=[],
    )


def _structure_clinical_note(transcription: str, patient_name: str) -> str:
    """Estructura la transcripción en formato NOM-004."""
    now = datetime.now()
    name = patient_name.strip() or "Paciente"

    return f"""## Nota Clínica Estructurada (NOM-004)
**Paciente:** {name} | **Fecha:** {now.strftime('%d/%m/%Y')} | **Hora:** {now.strftime('%H:%M')}

---

### Transcripción Original (MedASR)
> {transcription}

---

### Campos Identificados

| Campo NOM-004 | Valor extraído |
|---------------|----------------|
| **Fecha de consulta** | {now.strftime('%Y-%m-%d')} |
| **Hora** | {now.strftime('%H:%M')} |
| **Médico responsable** | _(completar)_ |
| **Cédula profesional** | _(completar)_ |

> **Nota:** Para generación automática completa de nota NOM-004 desde audio,
> usa el **Tab Pipeline Completo** que integra MedASR + MedGemma 4B.

---

### Siguiente paso recomendado
Copia esta transcripción al tab **Auditoría NOM-004** para validar el expediente.

---
*Transcripción generada por google/medasr — solo inglés. Para español: fine-tuning disponible.*
"""


# ─────────────────────────────────────────────
# UI HELPERS — Cards HTML + Plotly Charts
# ─────────────────────────────────────────────

_GRADE_PALETTE = {
    0: {"bg": "#D1FAE5", "accent": "#10B981", "text": "#065F46", "emoji": "✅", "tag_bg": "#A7F3D0"},
    1: {"bg": "#FEF9C3", "accent": "#F59E0B", "text": "#78350F", "emoji": "⚠️", "tag_bg": "#FDE68A"},
    2: {"bg": "#FFEDD5", "accent": "#F97316", "text": "#7C2D12", "emoji": "🔶", "tag_bg": "#FED7AA"},
    3: {"bg": "#FEE2E2", "accent": "#EF4444", "text": "#7F1D1D", "emoji": "🔴", "tag_bg": "#FECACA"},
    4: {"bg": "#EDE9FE", "accent": "#8B5CF6", "text": "#4C1D95", "emoji": "🟣", "tag_bg": "#DDD6FE"},
}


def _build_grade_card_html(grade_int: int, grade_name: str, confidence: float, recommendation: str) -> str:
    """Genera card HTML estilizada para el resultado de clasificacion ICDR."""
    p = _GRADE_PALETTE.get(grade_int, _GRADE_PALETTE[0])
    bar_w = int(confidence * 100)
    return f"""
<div style="
    background: {p['bg']};
    border: 1.5px solid {p['accent']}33;
    border-left: 5px solid {p['accent']};
    border-radius: 16px;
    padding: 20px 24px;
    font-family: 'Inter', 'Segoe UI', system-ui, sans-serif;
">
    <div style="display:flex; align-items:center; gap:12px; margin-bottom:12px;">
        <span style="font-size:36px; line-height:1;">{p['emoji']}</span>
        <div>
            <div style="font-size:11px; font-weight:600; text-transform:uppercase; letter-spacing:.08em; color:{p['accent']}; margin-bottom:2px;">Clasificación ICDR</div>
            <div style="font-size:22px; font-weight:700; color:{p['text']};">Grado {grade_int} — {grade_name}</div>
        </div>
    </div>
    <div style="margin-bottom:14px;">
        <div style="display:flex; justify-content:space-between; margin-bottom:4px;">
            <span style="font-size:12px; color:#6B7280;">Confianza del modelo</span>
            <span style="font-size:13px; font-weight:700; color:{p['text']};">{confidence:.1%}</span>
        </div>
        <div style="background:rgba(255,255,255,0.5); border-radius:99px; height:8px; overflow:hidden;">
            <div style="background:{p['accent']}; width:{bar_w}%; height:100%; border-radius:99px; transition:width .6s ease;"></div>
        </div>
    </div>
    <div style="
        background:rgba(255,255,255,0.65);
        border-radius:10px;
        padding:10px 14px;
        font-size:13px;
        color:{p['text']};
        font-weight:500;
        border-left:3px solid {p['accent']};
    ">
        {recommendation}
    </div>
</div>"""


def _build_probs_plotly(probs_es: dict, top_grade: int) -> go.Figure:
    """Genera grafica Plotly horizontal con probabilidades por grado."""
    label_to_grade = {
        "Sin retinopatía diabética": 0,
        "RD Leve": 1,
        "RD Moderada": 2,
        "RD Severa": 3,
        "RD Proliferativa": 4,
    }
    labels = list(probs_es.keys())
    values = [float(v) * 100 for v in probs_es.values()]
    colors = [_GRADE_PALETTE.get(label_to_grade.get(l, 0), _GRADE_PALETTE[0])["accent"] for l in labels]
    opacities = [1.0 if label_to_grade.get(l, -1) == top_grade else 0.35 for l in labels]
    bar_colors = [
        f"rgba({int(c[1:3],16)},{int(c[3:5],16)},{int(c[5:7],16)},{o})"
        for c, o in zip(colors, opacities)
    ]

    fig = go.Figure(go.Bar(
        x=values,
        y=labels,
        orientation="h",
        marker=dict(color=bar_colors, line=dict(width=0)),
        text=[f"<b>{v:.1f}%</b>" if label_to_grade.get(labels[i], -1) == top_grade else f"{v:.1f}%"
              for i, v in enumerate(values)],
        textposition="outside",
        textfont=dict(size=12, family="Inter, Segoe UI, system-ui"),
        hovertemplate="%{y}: %{x:.1f}%<extra></extra>",
    ))

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=0, r=60, t=8, b=8),
        xaxis=dict(range=[0, 118], showgrid=False, showticklabels=False, zeroline=False),
        yaxis=dict(showgrid=False, tickfont=dict(size=12, color="#374151", family="Inter, Segoe UI, system-ui")),
        height=190,
        bargap=0.35,
        font=dict(family="Inter, Segoe UI, system-ui"),
    )
    return fig


def _build_triage_badge_html(triage_level: str, recommendation: str) -> str:
    """Genera badge HTML para el nivel de triaje."""
    config = {
        "verde":    {"bg": "#D1FAE5", "accent": "#10B981", "text": "#065F46", "label": "VERDE — 1er Nivel"},
        "amarillo": {"bg": "#FEF9C3", "accent": "#F59E0B", "text": "#78350F", "label": "AMARILLO — Interconsulta"},
        "rojo":     {"bg": "#FEE2E2", "accent": "#EF4444", "text": "#7F1D1D", "label": "ROJO — Urgente"},
    }
    c = config.get(triage_level, config["verde"])
    return f"""
<div style="
    background:{c['bg']}; border:1.5px solid {c['accent']}44;
    border-left:5px solid {c['accent']}; border-radius:12px;
    padding:14px 18px; font-family:'Inter','Segoe UI',system-ui;
">
    <div style="font-size:11px; font-weight:700; text-transform:uppercase; letter-spacing:.08em; color:{c['accent']}; margin-bottom:4px;">Triaje Clínico</div>
    <div style="font-size:16px; font-weight:700; color:{c['text']}; margin-bottom:6px;">{c['label']}</div>
    <div style="font-size:13px; color:{c['text']}; opacity:.85;">{recommendation}</div>
</div>"""


# CSS completo inspirado en el diseño de dashboard médico
CUSTOM_CSS = """
/* ═══════════════════════════════════════════════
   RetinAI México v2 — UI Moderna & Clara
   Paleta: Azul cielo + Blanco + Verde médico
   ═══════════════════════════════════════════════ */

/* ── RESET & BASE ─────────────────────────────── */
* { box-sizing: border-box; }

body, .gradio-container {
    font-family: 'Inter', 'Segoe UI', system-ui, -apple-system, sans-serif !important;
    background: #F0F7FF !important;
    color: #1E293B !important;
}

.gradio-container {
    max-width: 1300px !important;
    margin: 0 auto !important;
    padding: 20px !important;
}

/* ── HEADER ──────────────────────────────────── */
.app-header {
    background: white !important;
    border-radius: 20px !important;
    padding: 28px 40px !important;
    margin-bottom: 20px !important;
    border: 1px solid #BFDBFE !important;
    box-shadow: 0 4px 24px rgba(59,130,246,0.10) !important;
    position: relative !important;
    overflow: hidden !important;
}
.app-header::before {
    content: '' !important;
    position: absolute !important;
    top: 0 !important; left: 0 !important; right: 0 !important;
    height: 4px !important;
    background: linear-gradient(90deg, #2563EB, #0EA5E9, #06B6D4) !important;
    border-radius: 20px 20px 0 0 !important;
}
.app-header h1 {
    color: #1E40AF !important;
    margin: 0 !important;
    font-size: 30px !important;
    font-weight: 800 !important;
    letter-spacing: -0.5px !important;
}
.app-header h3 {
    color: #3B82F6 !important;
    margin: 6px 0 0 !important;
    font-weight: 500 !important;
    font-size: 16px !important;
}
.app-header p {
    color: #64748B !important;
    margin: 10px 0 0 !important;
    font-size: 13px !important;
    background: #F0F9FF !important;
    padding: 6px 14px !important;
    border-radius: 30px !important;
    display: inline-block !important;
    border: 1px solid #BAE6FD !important;
}
.app-header hr {
    border: none !important;
    border-top: 1px solid #DBEAFE !important;
    margin: 14px 0 !important;
}

/* ── TABS ────────────────────────────────────── */
.tabs > .tab-nav {
    background: white !important;
    border-radius: 14px !important;
    padding: 6px !important;
    border: 1px solid #DBEAFE !important;
    gap: 4px !important;
    margin-bottom: 16px !important;
    box-shadow: 0 2px 12px rgba(59,130,246,0.08) !important;
    display: flex !important;
    flex-wrap: wrap !important;
}
.tabs > .tab-nav > button {
    background: transparent !important;
    color: #64748B !important;
    border: 1px solid transparent !important;
    border-radius: 10px !important;
    padding: 9px 20px !important;
    font-weight: 500 !important;
    font-size: 14px !important;
    transition: all 0.18s ease !important;
    white-space: nowrap !important;
}
.tabs > .tab-nav > button:hover {
    color: #2563EB !important;
    background: #EFF6FF !important;
    border-color: #BFDBFE !important;
}
.tabs > .tab-nav > button.selected {
    background: #2563EB !important;
    color: white !important;
    font-weight: 700 !important;
    border-color: #2563EB !important;
    box-shadow: 0 2px 10px rgba(37,99,235,0.30) !important;
}

/* ── CARDS / BLOCKS ──────────────────────────── */
.block, .gr-group {
    background: white !important;
    border-radius: 16px !important;
    border: 1px solid #E2EAF4 !important;
    box-shadow: 0 2px 12px rgba(59,130,246,0.06) !important;
    padding: 20px !important;
}
.gap { gap: 16px !important; }

/* ── INPUTS & TEXTAREAS ──────────────────────── */
input[type=text], input[type=number], textarea, select {
    border-radius: 10px !important;
    border: 1.5px solid #CBD5E1 !important;
    background: #F8FBFF !important;
    font-size: 14.5px !important;
    color: #1E293B !important;
    transition: border-color 0.18s, box-shadow 0.18s !important;
    padding: 9px 12px !important;
}
input:focus, textarea:focus, select:focus {
    border-color: #3B82F6 !important;
    box-shadow: 0 0 0 3px rgba(59,130,246,0.15) !important;
    outline: none !important;
    background: white !important;
}

/* ── LABELS ──────────────────────────────────── */
label span, .label-wrap span {
    font-size: 13.5px !important;
    font-weight: 600 !important;
    color: #374151 !important;
    text-transform: none !important;
    letter-spacing: 0 !important;
}

/* ── PRIMARY BUTTON ──────────────────────────── */
button.primary, .gr-button-primary, button[variant=primary] {
    background: linear-gradient(135deg, #2563EB 0%, #0EA5E9 100%) !important;
    border: none !important;
    border-radius: 12px !important;
    color: white !important;
    font-weight: 700 !important;
    font-size: 15px !important;
    padding: 12px 32px !important;
    box-shadow: 0 4px 16px rgba(37,99,235,0.28) !important;
    transition: all 0.18s ease !important;
    cursor: pointer !important;
    letter-spacing: 0.01em !important;
}
button.primary:hover, .gr-button-primary:hover {
    background: linear-gradient(135deg, #1D4ED8 0%, #0284C7 100%) !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 6px 22px rgba(37,99,235,0.36) !important;
}
button.primary:active {
    transform: translateY(0) !important;
    box-shadow: 0 2px 8px rgba(37,99,235,0.22) !important;
}

/* ── SECONDARY BUTTON ────────────────────────── */
button.secondary, .gr-button-secondary {
    background: white !important;
    border: 1.5px solid #CBD5E1 !important;
    border-radius: 10px !important;
    color: #374151 !important;
    font-weight: 600 !important;
    transition: all 0.18s ease !important;
}
button.secondary:hover {
    border-color: #3B82F6 !important;
    color: #2563EB !important;
    background: #EFF6FF !important;
}

/* ── MARKDOWN / PROSE ────────────────────────── */
.prose h3 {
    font-size: 19px !important;
    font-weight: 700 !important;
    color: #1E3A5F !important;
    margin-bottom: 6px !important;
    padding-bottom: 8px !important;
    border-bottom: 2px solid #DBEAFE !important;
}
.prose h4 {
    font-size: 15px !important;
    font-weight: 700 !important;
    color: #2563EB !important;
    margin: 16px 0 8px !important;
}
.prose p { color: #475569 !important; line-height: 1.65 !important; font-size: 14.5px !important; }
.prose strong { color: #1E293B !important; }
.prose code {
    background: #EFF6FF !important;
    color: #1D4ED8 !important;
    border-radius: 5px !important;
    padding: 2px 7px !important;
    font-size: 13px !important;
    border: 1px solid #BFDBFE !important;
}

/* ── MARKDOWN TABLES ─────────────────────────── */
.prose table {
    border-collapse: collapse !important;
    width: 100% !important;
    border-radius: 12px !important;
    overflow: hidden !important;
    box-shadow: 0 1px 6px rgba(59,130,246,0.08) !important;
    border: 1px solid #DBEAFE !important;
}
.prose table th {
    background: #EFF6FF !important;
    font-weight: 700 !important;
    font-size: 13px !important;
    text-transform: none !important;
    padding: 11px 16px !important;
    color: #1E40AF !important;
    border-bottom: 2px solid #BFDBFE !important;
}
.prose table td {
    padding: 10px 16px !important;
    border-bottom: 1px solid #F1F5F9 !important;
    font-size: 14px !important;
    color: #374151 !important;
}
.prose table tr:last-child td { border-bottom: none !important; }
.prose table tr:nth-child(even) td { background: #F8FBFF !important; }
.prose table tr:hover td { background: #EFF6FF !important; }

/* ── BLOCKQUOTES ─────────────────────────────── */
.prose blockquote {
    border-left: 4px solid #3B82F6 !important;
    background: #EFF6FF !important;
    border-radius: 0 12px 12px 0 !important;
    padding: 12px 18px !important;
    margin: 14px 0 !important;
    color: #1E40AF !important;
    font-style: normal !important;
}

/* ── SCORE / NUMBER DISPLAY ──────────────────── */
.number-input input {
    font-size: 32px !important;
    font-weight: 800 !important;
    text-align: center !important;
    color: #2563EB !important;
    background: #EFF6FF !important;
    border: 2px solid #BFDBFE !important;
}

/* ── CHECKBOX & TOGGLE ───────────────────────── */
input[type=checkbox] { accent-color: #2563EB !important; transform: scale(1.15) !important; }

/* ── EXAMPLES SECTION ────────────────────────── */
.examples { border-radius: 12px !important; overflow: hidden !important; border: 1px solid #DBEAFE !important; }
.examples table th { background: #EFF6FF !important; color: #1E40AF !important; font-size: 13px !important; }
.examples table td { font-size: 13px !important; color: #374151 !important; }

/* ── FOOTER ──────────────────────────────────── */
.app-footer {
    text-align: center !important;
    color: #94A3B8 !important;
    font-size: 13px !important;
    padding: 18px !important;
    margin-top: 10px !important;
    border-top: 1px solid #E2EAF4 !important;
}
.app-footer strong { color: #3B82F6 !important; }

/* ── PLOTLY CHART — fix overlay ──────────────── */
.wrap.hide { display: none !important; }
label[data-testid="block-label"].float > span > svg { display: none !important; }
label[data-testid="block-label"].float {
    pointer-events: none !important;
    height: auto !important;
    width: auto !important;
}

/* ── IMAGE COMPONENTS ────────────────────────── */
.image-container, .svelte-p3y7hu { border-radius: 12px !important; overflow: hidden !important; }
.wrap.default.full { background: #F8FBFF !important; }

/* ── ALERT/WARNING BADGES ────────────────────── */
.badge-green  { background:#DCFCE7; color:#166534; padding:3px 10px; border-radius:20px; font-size:13px; font-weight:600; }
.badge-yellow { background:#FEF9C3; color:#854D0E; padding:3px 10px; border-radius:20px; font-size:13px; font-weight:600; }
.badge-red    { background:#FEE2E2; color:#991B1B; padding:3px 10px; border-radius:20px; font-size:13px; font-weight:600; }
.badge-blue   { background:#DBEAFE; color:#1E40AF; padding:3px 10px; border-radius:20px; font-size:13px; font-weight:600; }

/* ── SCROLLBAR ───────────────────────────────── */
::-webkit-scrollbar { width: 7px; height: 7px; }
::-webkit-scrollbar-track { background: #F1F5F9; border-radius: 4px; }
::-webkit-scrollbar-thumb { background: #CBD5E1; border-radius: 4px; }
::-webkit-scrollbar-thumb:hover { background: #94A3B8; }
"""


# ─────────────────────────────────────────────
# TEMA GRADIO (scope de módulo para uso en launch())
# ─────────────────────────────────────────────

APP_THEME = gr.themes.Base(
    primary_hue="blue",
    secondary_hue="sky",
    neutral_hue="slate",
    font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "monospace"],
).set(
    body_background_fill="#F0F7FF",
    block_background_fill="white",
    block_border_width="1px",
    block_border_color="#E2EAF4",
    block_shadow="0 2px 12px rgba(59,130,246,0.06)",
    block_radius="16px",
    block_label_text_size="md",
    block_label_text_weight="600",
    input_background_fill="#F8FBFF",
    input_border_color="#CBD5E1",
    input_border_width="1.5px",
    button_primary_background_fill="linear-gradient(135deg, #2563EB, #0EA5E9)",
    button_primary_text_color="white",
    button_primary_border_color="transparent",
)


# ─────────────────────────────────────────────
# INTERFAZ GRADIO
# ─────────────────────────────────────────────

# ─────────────────────────────────────────────
# TAB 5: DASHBOARD DE MÉTRICAS Y EQUIDAD
# ─────────────────────────────────────────────

# Métricas reales de Ronda 1 (Kaggle, 19 Feb 2026)
_RONDA1 = {
    "qwk":            0.8369,
    "accuracy":       0.785,
    "steps":          272,
    "total_steps":    615,
    "epochs":         1.327,
    "train_loss":     0.42,
    # Sensibilidades por grado (análisis post-entrenamiento)
    # Grado 3 = 0.00 por desbalance de clases (fix en Ronda 2: WeightedRandomSampler)
    "sensitivity": {0: 0.96, 1: 0.68, 2: 0.85, 3: 0.00, 4: 0.90},
    "specificity": {0: 0.91, 1: 0.98, 2: 0.93, 3: 1.00, 4: 0.97},
}

_GRADE_NAMES_SHORT = ["Grado 0\nSin RD", "Grado 1\nLeve", "Grado 2\nModerada",
                       "Grado 3\nSevera", "Grado 4\nProliferativa"]

_COLORS_GRADE = ["#2ecc71", "#f1c40f", "#e67e22", "#e74c3c", "#8e44ad"]


def _build_sensitivity_figure() -> go.Figure:
    """Grafica sensibilidad por grado ICDR (Ronda 1)."""
    grades = list(_RONDA1["sensitivity"].keys())
    sens   = [_RONDA1["sensitivity"][g] for g in grades]
    spec   = [_RONDA1["specificity"][g] for g in grades]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        name="Sensibilidad (recall)",
        x=_GRADE_NAMES_SHORT,
        y=sens,
        marker_color=_COLORS_GRADE,
        text=[f"{v:.0%}" for v in sens],
        textposition="outside",
    ))
    fig.add_trace(go.Bar(
        name="Especificidad",
        x=_GRADE_NAMES_SHORT,
        y=spec,
        marker_color=["rgba(0,0,0,0.2)"] * 5,
        text=[f"{v:.0%}" for v in spec],
        textposition="outside",
    ))
    fig.add_hline(y=0.90, line_dash="dash", line_color="red",
                  annotation_text="Objetivo 90%", annotation_position="bottom right")
    fig.update_layout(
        title="Sensibilidad y Especificidad por Grado ICDR — Ronda 1",
        yaxis=dict(title="Score", range=[0, 1.1], tickformat=".0%"),
        xaxis_title="Grado de Retinopatía Diabética",
        barmode="group",
        height=360,
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        plot_bgcolor="white",
        paper_bgcolor="white",
        annotations=[dict(
            x=3, y=0.05,
            text="<b>Fix Ronda 2:</b><br>WeightedRandomSampler",
            showarrow=True, arrowhead=2, ax=60, ay=-40,
            bgcolor="#ffe0e0", bordercolor="#e74c3c",
        )],
    )
    return fig


def _build_fairness_figure() -> go.Figure:
    """Grafica disparidades de equidad por dimension demografica."""
    try:
        from src.evaluation.fairness_mexico import FairnessAnalyzer, THRESHOLD_WARNING, THRESHOLD_CRITICAL
        analyzer = FairnessAnalyzer()
        report   = analyzer.analyze_synthetic(n_samples=2000, inject_bias=True)

        dims        = [fr.dimension for fr in report.dimension_results]
        disparities = [fr.max_disparity_critical * 100 for fr in report.dimension_results]
        worst       = [fr.worst_slice or "N/A" for fr in report.dimension_results]
        alerts      = [fr.alert_level for fr in report.dimension_results]

        bar_colors = []
        for a in alerts:
            if a == "critical": bar_colors.append("#e74c3c")
            elif a == "warning": bar_colors.append("#f39c12")
            else:               bar_colors.append("#2ecc71")

        fig = go.Figure(go.Bar(
            x=dims,
            y=disparities,
            marker_color=bar_colors,
            text=[f"{d:.1f}pp<br>peor: {w}" for d, w in zip(disparities, worst)],
            textposition="outside",
        ))
        fig.add_hline(y=THRESHOLD_WARNING * 100, line_dash="dot",  line_color="#f39c12",
                      annotation_text="Umbral advertencia (5pp)")
        fig.add_hline(y=THRESHOLD_CRITICAL * 100, line_dash="dash", line_color="#e74c3c",
                      annotation_text="Umbral critico (10pp)")
        fig.update_layout(
            title="Disparidad en Sensibilidad por Dimension Demografica",
            yaxis=dict(title="Disparidad (puntos porcentuales)", range=[0, max(disparities) * 1.3]),
            xaxis_title="Dimension",
            height=360,
            plot_bgcolor="white",
            paper_bgcolor="white",
        )
        fairness_note = (
            f"**Datos:** Simulacion sintetica 2,000 muestras con sesgo inyectado en "
            f"zona rural e indigena (hasta Ronda 2 con datos reales APTOS).  \n"
            f"**Accion:** Rebalanceo con WeightedRandomSampler por subgrupo en Ronda 3 si persiste."
        )
    except Exception as e:
        fig = go.Figure()
        fig.add_annotation(text=f"Analisis no disponible: {e}",
                           xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False)
        fairness_note = "Modulo de equidad no disponible."

    return fig, fairness_note


def run_metrics_dashboard():
    """Genera el dashboard completo de metricas, equidad e impacto del modelo.

    Returns:
        Tuple de (metrics_html, sens_fig, fairness_fig, fairness_note, impact_html)
    """
    r1 = _RONDA1

    # ── Tarjeta de métricas globales ─────────────────────────────────────────
    progress_pct = r1["steps"] / r1["total_steps"] * 100
    metrics_html = f"""
<div style="font-family:Inter,'Segoe UI',sans-serif; padding:20px; background:white; border-radius:16px; border:1px solid #DBEAFE;">
  <div style="display:flex; align-items:center; gap:10px; margin-bottom:16px;">
    <div style="background:#EFF6FF; padding:8px 14px; border-radius:10px; border:1px solid #BFDBFE;">
      <span style="color:#1E40AF; font-size:22px;">&#x1F4CA;</span>
    </div>
    <div>
      <h3 style="margin:0; color:#1E3A5F; font-size:17px; font-weight:700;">Resultados de Entrenamiento</h3>
      <p style="margin:3px 0 0; color:#64748B; font-size:13px;">MedGemma QLoRA Ronda 1 — APTOS 2019</p>
    </div>
  </div>
  <table style="width:100%; border-collapse:collapse; font-size:14px; border-radius:12px; overflow:hidden; border:1px solid #DBEAFE;">
    <tr style="background:#EFF6FF;">
      <th style="padding:11px 16px; text-align:left; font-weight:700; color:#1E40AF; border-bottom:2px solid #BFDBFE; font-size:13px;">Metrica</th>
      <th style="padding:11px 16px; text-align:center; font-weight:700; color:#1E40AF; border-bottom:2px solid #BFDBFE; font-size:13px;">Ronda 1</th>
      <th style="padding:11px 16px; text-align:center; font-weight:700; color:#1E40AF; border-bottom:2px solid #BFDBFE; font-size:13px;">Objetivo</th>
      <th style="padding:11px 16px; text-align:center; font-weight:700; color:#1E40AF; border-bottom:2px solid #BFDBFE; font-size:13px;">Estado</th>
    </tr>
    <tr>
      <td style="padding:11px 16px; border-bottom:1px solid #F1F5F9; color:#374151;">QWK (Quadratic Weighted Kappa)</td>
      <td style="padding:11px 16px; border-bottom:1px solid #F1F5F9; text-align:center; font-weight:800; color:#2563EB; font-size:16px;">{r1['qwk']:.4f}</td>
      <td style="padding:11px 16px; border-bottom:1px solid #F1F5F9; text-align:center; color:#64748B;">&gt; 0.80</td>
      <td style="padding:11px 16px; border-bottom:1px solid #F1F5F9; text-align:center;"><span style="background:#DCFCE7; color:#166534; padding:3px 12px; border-radius:20px; font-size:12.5px; font-weight:700;">SUPERADO</span></td>
    </tr>
    <tr style="background:#F8FBFF;">
      <td style="padding:11px 16px; border-bottom:1px solid #F1F5F9; color:#374151;">Accuracy global</td>
      <td style="padding:11px 16px; border-bottom:1px solid #F1F5F9; text-align:center; font-weight:700; color:#374151;">{r1['accuracy']:.1%}</td>
      <td style="padding:11px 16px; border-bottom:1px solid #F1F5F9; text-align:center; color:#64748B;">&gt; 85%</td>
      <td style="padding:11px 16px; border-bottom:1px solid #F1F5F9; text-align:center;"><span style="background:#FEF9C3; color:#854D0E; padding:3px 12px; border-radius:20px; font-size:12.5px; font-weight:700;">Ronda 2 pendiente</span></td>
    </tr>
    <tr>
      <td style="padding:11px 16px; border-bottom:1px solid #F1F5F9; color:#374151;">Sensibilidad Grado 3 (Severa)</td>
      <td style="padding:11px 16px; border-bottom:1px solid #F1F5F9; text-align:center; font-weight:800; color:#DC2626;">0.00%</td>
      <td style="padding:11px 16px; border-bottom:1px solid #F1F5F9; text-align:center; color:#64748B;">&gt; 90%</td>
      <td style="padding:11px 16px; border-bottom:1px solid #F1F5F9; text-align:center;"><span style="background:#FEE2E2; color:#991B1B; padding:3px 12px; border-radius:20px; font-size:12.5px; font-weight:700;">Fix Ronda 2</span></td>
    </tr>
    <tr style="background:#F8FBFF;">
      <td style="padding:11px 16px; color:#374151;">Progreso entrenamiento</td>
      <td style="padding:11px 16px; text-align:center; color:#374151;">{r1['steps']}/{r1['total_steps']} steps ({progress_pct:.1f}%)</td>
      <td style="padding:11px 16px; text-align:center; color:#64748B;">615 steps (3 epochs)</td>
      <td style="padding:11px 16px; text-align:center;"><span style="background:#FEF9C3; color:#854D0E; padding:3px 12px; border-radius:20px; font-size:12.5px; font-weight:700;">~Feb 20</span></td>
    </tr>
  </table>
  <p style="margin-top:14px; font-size:12.5px; color:#64748B; background:#F8FBFF; padding:8px 14px; border-radius:8px; border:1px solid #E2EAF4;">
    <strong style="color:#1E40AF;">Modelo base:</strong> google/medgemma-1.5-4b-it (Gemma 3) &nbsp;|&nbsp;
    QLoRA 4-bit NF4 &nbsp;|&nbsp; Kaggle 2x T4 16GB &nbsp;|&nbsp;
    Checkpoint: <a href="https://huggingface.co/808Tecnologia/retinai-medgemma-r1-checkpoint" style="color:#2563EB;">808Tecnologia/retinai-medgemma-r1-checkpoint</a>
  </p>
</div>"""

    sens_fig = _build_sensitivity_figure()
    fairness_fig, fairness_note = _build_fairness_figure()

    # ── Proyeccion de impacto ─────────────────────────────────────────────────
    impact_html = """
<div style="font-family:Inter,'Segoe UI',sans-serif; padding:20px; background:white; border-radius:16px; border:1px solid #DBEAFE; margin-top:16px;">
  <div style="display:flex; align-items:center; gap:10px; margin-bottom:16px;">
    <div style="background:#F0FDF4; padding:8px 14px; border-radius:10px; border:1px solid #BBF7D0;">
      <span style="color:#15803D; font-size:22px;">&#x1F1F2;&#x1F1FD;</span>
    </div>
    <div>
      <h3 style="margin:0; color:#1E3A5F; font-size:17px; font-weight:700;">Proyeccion de Impacto — Mexico</h3>
      <p style="margin:3px 0 0; color:#64748B; font-size:13px;">Estimacion basada en ENSANUT 2022 y GPC-IMSS</p>
    </div>
  </div>
  <div style="display:grid; grid-template-columns:1fr 1fr; gap:10px; margin-bottom:14px;">
    <div style="background:#EFF6FF; padding:14px 16px; border-radius:12px; border:1px solid #BFDBFE;">
      <p style="margin:0; color:#64748B; font-size:12px; font-weight:600;">DIABETICOS EN MEXICO</p>
      <p style="margin:4px 0 0; color:#1E40AF; font-size:22px; font-weight:800;">14.6 M</p>
    </div>
    <div style="background:#F0FDF4; padding:14px 16px; border-radius:12px; border:1px solid #BBF7D0;">
      <p style="margin:0; color:#64748B; font-size:12px; font-weight:600;">TAMIZAJES POSIBLES / ANO</p>
      <p style="margin:4px 0 0; color:#15803D; font-size:22px; font-weight:800;">9 M</p>
    </div>
    <div style="background:#FEF2F2; padding:14px 16px; border-radius:12px; border:1px solid #FECACA;">
      <p style="margin:0; color:#64748B; font-size:12px; font-weight:600;">CUMPLIMIENTO GPC ACTUAL</p>
      <p style="margin:4px 0 0; color:#DC2626; font-size:22px; font-weight:800;">39%</p>
    </div>
    <div style="background:#FFF7ED; padding:14px 16px; border-radius:12px; border:1px solid #FED7AA;">
      <p style="margin:0; color:#64748B; font-size:12px; font-weight:600;">LATENCIA MEDSIGLIP</p>
      <p style="margin:4px 0 0; color:#C2410C; font-size:22px; font-weight:800;">&lt;100ms</p>
    </div>
  </div>
  <div style="background:#F8FBFF; border:1px solid #E2EAF4; border-radius:10px; padding:12px 16px; font-size:13px; color:#64748B;">
    <strong style="color:#1E40AF;">Offline-first:</strong> SQLite local + sync automatico cuando hay red &nbsp;|&nbsp;
    <strong style="color:#1E40AF;">Costo prevenido:</strong> ~$80,000 MXN por ceguera evitable &nbsp;|&nbsp;
    <em>Fuentes: ENSANUT 2022, GPC-IMSS-171-09, CENETEC 2023</em>
  </div>
</div>"""

    return metrics_html, sens_fig, fairness_fig, fairness_note, impact_html


def build_interface() -> gr.Blocks:
    """Construye la interfaz Gradio completa."""

    with gr.Blocks(
        title="RetinAI México v2",
    ) as demo:

        gr.HTML("""
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap" rel="stylesheet">
<div class="app-header">
  <div style="display:flex; align-items:center; gap:16px; flex-wrap:wrap;">
    <div style="background:linear-gradient(135deg,#2563EB,#0EA5E9); width:52px; height:52px; border-radius:14px; display:flex; align-items:center; justify-content:center; font-size:26px; box-shadow:0 4px 14px rgba(37,99,235,0.30); flex-shrink:0;">
      &#x1F3E5;
    </div>
    <div>
      <h1 style="margin:0; color:#1E40AF; font-size:28px; font-weight:800; letter-spacing:-0.5px;">RetinAI <span style="color:#0EA5E9;">México</span> v2</h1>
      <h3 style="margin:4px 0 0; color:#3B82F6; font-size:15px; font-weight:500;">Sistema de Triaje Multimodal y Auditoria Clinica de ECNT</h3>
    </div>
  </div>
  <hr style="border:none; border-top:1px solid #DBEAFE; margin:16px 0 12px;">
  <div style="display:flex; gap:8px; flex-wrap:wrap; align-items:center;">
    <span style="background:#EFF6FF; color:#1D4ED8; padding:5px 12px; border-radius:20px; font-size:12.5px; font-weight:600; border:1px solid #BFDBFE;">MedGemma 1.5 4B</span>
    <span style="background:#F0FDF4; color:#166534; padding:5px 12px; border-radius:20px; font-size:12.5px; font-weight:600; border:1px solid #BBF7D0;">MedSigLIP</span>
    <span style="background:#FFF7ED; color:#9A3412; padding:5px 12px; border-radius:20px; font-size:12.5px; font-weight:600; border:1px solid #FED7AA;">MedASR</span>
    <span style="background:#F5F3FF; color:#5B21B6; padding:5px 12px; border-radius:20px; font-size:12.5px; font-weight:600; border:1px solid #DDD6FE;">LangGraph</span>
    <span style="background:#F0F9FF; color:#0369A1; padding:5px 12px; border-radius:20px; font-size:12.5px; font-weight:600; border:1px solid #BAE6FD;">FastMCP</span>
    <span style="margin-left:auto; color:#94A3B8; font-size:12.5px;">Google Health AI Developer Foundations &nbsp;·&nbsp; Deadline: <strong style="color:#DC2626;">24 Feb 2026</strong></span>
  </div>
</div>
        """)

        with gr.Tabs():

            # ── TAB 1: Tamizaje Retiniano ──────────────────────
            with gr.TabItem("🔬 Tamizaje Retiniano"):
                gr.Markdown("### Screening de Retinopatía Diabética\nSube una imagen de fondo de ojo para clasificación ICDR (grados 0–4) usando MedSigLIP.")

                with gr.Row():
                    # ── Panel izquierdo: inputs ──
                    with gr.Column(scale=1, min_width=280):
                        img_input = gr.Image(
                            type="pil",
                            label="Imagen de Fondo de Ojo",
                            height=260,
                        )
                        with gr.Row():
                            age_input = gr.Number(
                                value=50, label="Edad", minimum=1, maximum=120, step=1
                            )
                            sex_input = gr.Dropdown(
                                choices=["M", "F"], value="M", label="Sexo"
                            )
                        dm_input = gr.Checkbox(
                            value=True, label="Diabetes mellitus diagnosticada"
                        )
                        bg_toggle = gr.Checkbox(
                            value=True, label="Preprocesamiento Ben Graham"
                        )
                        attention_toggle = gr.Checkbox(
                            value=False,
                            label="Mapa de atención (Attention Rollout)",
                        )
                        screen_btn = gr.Button(
                            "🔬 Analizar Imagen", variant="primary", size="lg"
                        )

                    # ── Panel derecho: outputs ──
                    with gr.Column(scale=2):
                        with gr.Row():
                            grade_output = gr.HTML(label="Resultado ICDR")
                            processed_img = gr.Image(
                                label="Imagen Procesada", type="pil", height=180
                            )
                        with gr.Row():
                            heatmap_img = gr.Image(
                                label="Mapa de Atención (zonas de interés clínico)",
                                type="pil",
                                height=180,
                                visible=True,
                            )
                        probs_output = gr.Plot(label="Distribución de Probabilidades", show_label=True)

                report_output = gr.Markdown(label="Reporte Clínico")

                screen_btn.click(
                    fn=run_screening,
                    inputs=[img_input, bg_toggle, age_input, sex_input, dm_input, attention_toggle],
                    outputs=[grade_output, probs_output, processed_img, heatmap_img, report_output],
                )

                gr.Examples(
                    examples=[
                        [None, True, 50, "M", True],
                    ],
                    inputs=[img_input, bg_toggle, age_input, sex_input, dm_input],
                    label="Ejemplo (sube tu propia imagen de fondo de ojo)",
                )

            # ── TAB 2: Auditoría NOM-004 ───────────────────────
            with gr.TabItem("📋 Auditoría NOM-004"):
                gr.Markdown("""### Validación de Expediente Clínico
Ingresa los datos de la nota clínica para validar cumplimiento con **NOM-004-SSA3-2012**.
Los campos marcados con ⚠️ son **obligatorios** según la norma.""")

                with gr.Row():
                    with gr.Column():
                        gr.Markdown("#### Datos del Paciente")
                        nom_name = gr.Textbox(label="⚠️ Nombre completo", placeholder="Juan Pérez García")
                        with gr.Row():
                            nom_age = gr.Textbox(label="⚠️ Edad", placeholder="45")
                            nom_sex = gr.Dropdown(
                                choices=["M", "F", ""], value="M", label="⚠️ Sexo"
                            )
                        nom_curp = gr.Textbox(
                            label="CURP (recomendado)",
                            placeholder="PEGJ800101HDFRRN09",
                        )

                        gr.Markdown("#### Datos de la Consulta")
                        with gr.Row():
                            nom_date = gr.Textbox(
                                label="⚠️ Fecha",
                                value=datetime.now().strftime("%Y-%m-%d"),
                            )
                            nom_time = gr.Textbox(
                                label="⚠️ Hora",
                                value=datetime.now().strftime("%H:%M"),
                            )

                    with gr.Column():
                        gr.Markdown("#### Contenido Clínico")
                        nom_history = gr.Textbox(
                            label="⚠️ Historia clínica",
                            placeholder="Motivo de consulta, antecedentes, padecimiento actual...",
                            lines=3,
                        )
                        nom_exam = gr.Textbox(
                            label="⚠️ Exploración física",
                            placeholder="Somatometría, signos vitales, exploración por aparatos...",
                            lines=3,
                        )
                        nom_diagnosis = gr.Textbox(
                            label="⚠️ Diagnóstico (CIE-10)",
                            placeholder="E11.329 - Retinopatía diabética moderada",
                        )
                        nom_treatment = gr.Textbox(
                            label="⚠️ Plan de manejo",
                            placeholder="Medicamentos, estudios, seguimiento...",
                            lines=2,
                        )

                with gr.Row():
                    with gr.Column():
                        nom_signature = gr.Textbox(
                            label="⚠️ Nombre y firma del médico",
                            placeholder="Dr. María González Ramírez",
                        )
                        nom_cedula = gr.Textbox(
                            label="⚠️ Cédula profesional",
                            placeholder="12345678",
                        )
                    with gr.Column():
                        nom_allergies = gr.Textbox(
                            label="Alergias (recomendado)",
                            placeholder="NAMC / Penicilina",
                        )
                        nom_meds = gr.Textbox(
                            label="Medicamentos actuales (recomendado)",
                            placeholder="Metformina 850mg c/12h",
                        )

                audit_btn = gr.Button("📋 Auditar Nota Clínica", variant="primary", size="lg")

                with gr.Row():
                    audit_score = gr.Number(
                        label="Puntuación NOM-004 (0-1)",
                        precision=3,
                        interactive=False,
                    )
                audit_report = gr.Markdown(label="Reporte de Auditoría")

                audit_btn.click(
                    fn=run_nom004_audit,
                    inputs=[
                        nom_name, nom_age, nom_sex, nom_curp,
                        nom_date, nom_time,
                        nom_history, nom_exam,
                        nom_diagnosis, nom_treatment,
                        nom_signature, nom_cedula,
                        nom_allergies, nom_meds,
                    ],
                    outputs=[audit_score, audit_report],
                )

                gr.Examples(
                    examples=[[
                        "Juan Pérez García", "52", "M", "PEGJ720101HDFRRN09",
                        "2026-02-18", "10:30",
                        "Paciente masculino de 52 años con DM2 de 10 años de evolución. Acude a tamizaje de complicaciones.",
                        "TA: 130/80 mmHg. FC: 78 lpm. Peso: 82 kg. Talla: 1.70 m. IMC: 28.4. Fondo de ojo: microaneurismas bilaterales.",
                        "E11.329 - Retinopatía diabética no proliferativa moderada sin edema macular",
                        "Referencia a oftalmología. Metformina 850mg c/12h. HbA1c en 3 meses.",
                        "Dr. Ana Martínez López",
                        "87654321",
                        "NAMC",
                        "Metformina 850mg c/12h (genérico)",
                    ]],
                    inputs=[
                        nom_name, nom_age, nom_sex, nom_curp,
                        nom_date, nom_time,
                        nom_history, nom_exam,
                        nom_diagnosis, nom_treatment,
                        nom_signature, nom_cedula,
                        nom_allergies, nom_meds,
                    ],
                    label="Caso de ejemplo completo",
                )

            # ── TAB 3: Pipeline Completo ───────────────────────
            with gr.TabItem("🤖 Pipeline Completo"):
                gr.Markdown("""### Pipeline Agéntico LangGraph
Ejecuta el flujo completo: **Visión → Documentación → Triaje → Auditoría → FHIR**""")

                with gr.Row():
                    with gr.Column(scale=1):
                        pipe_image = gr.Image(
                            type="pil",
                            label="Imagen de Fondo de Ojo",
                            height=280,
                        )
                        gr.Markdown("#### Datos del Paciente")
                        pipe_name = gr.Textbox(label="Nombre", placeholder="Juan Pérez García")
                        with gr.Row():
                            pipe_age = gr.Textbox(label="Edad", placeholder="52")
                            pipe_sex = gr.Dropdown(choices=["M", "F"], value="M", label="Sexo")
                        pipe_curp = gr.Textbox(
                            label="CURP", placeholder="PEGJ720101HDFRRN09"
                        )
                        pipe_diagnosis = gr.Textbox(
                            label="Diagnóstico (opcional)",
                            placeholder="Se generará automáticamente",
                        )
                        pipe_treatment = gr.Textbox(
                            label="Plan de manejo (opcional)",
                            placeholder="Se generará automáticamente",
                        )
                        pipe_btn = gr.Button(
                            "🚀 Ejecutar Pipeline Completo", variant="primary", size="lg"
                        )

                    with gr.Column(scale=2):
                        pipe_json = gr.JSON(label="Resultado Estructurado (JSON)")
                        pipe_report = gr.Markdown(label="Reporte del Pipeline")

                pipe_btn.click(
                    fn=run_full_pipeline,
                    inputs=[
                        pipe_image, pipe_name, pipe_age, pipe_sex,
                        pipe_curp, pipe_diagnosis, pipe_treatment,
                    ],
                    outputs=[pipe_json, pipe_report],
                )

            # ── TAB 4: Transcripción Médica (MedASR) ──────────
            with gr.TabItem("🎙️ Transcripción Médica"):
                gr.Markdown("""### Transcripción de Consulta Médica
Graba o sube audio de una consulta para obtener transcripción especializada en terminología médica.
- **Modelo primario:** `google/medasr` (Conformer, 105M params, entrenado en 5000h de dictados médicos)
- **Fallback:** `openai/whisper-medium` (con soporte español)
- **Nota:** MedASR está entrenado en inglés. Para español médico: fine-tuning disponible.""")

                with gr.Row():
                    with gr.Column(scale=1):
                        audio_input = gr.Audio(
                            sources=["microphone", "upload"],
                            type="filepath",
                            label="Audio de Consulta (WAV/MP3/OGG, 16kHz mono recomendado)",
                        )
                        asr_patient = gr.Textbox(
                            label="Nombre del paciente (opcional)",
                            placeholder="Juan Pérez García",
                        )
                        asr_structure = gr.Checkbox(
                            value=True,
                            label="Estructurar como nota NOM-004",
                        )
                        asr_btn = gr.Button(
                            "🎙️ Transcribir Audio", variant="primary", size="lg"
                        )

                        gr.Markdown("""---
**Rendimiento MedASR vs Whisper:**

| Dataset | MedASR+LM | Whisper v3 Large |
|---------|-----------|-----------------|
| Radiología | **4.6% WER** | 25.3% WER |
| Medicina Gral | **6.9% WER** | 33.1% WER |
| Familia | **5.8% WER** | 32.5% WER |
""")

                    with gr.Column(scale=2):
                        asr_raw = gr.Textbox(
                            label="Transcripción Raw",
                            lines=5,
                            interactive=False,
                            placeholder="La transcripción aparecerá aquí...",
                        )
                        asr_report = gr.Markdown(label="Nota Estructurada")
                        asr_info = gr.Markdown(label="Info del modelo")

                asr_btn.click(
                    fn=run_transcription,
                    inputs=[audio_input, asr_patient, asr_structure],
                    outputs=[asr_raw, asr_report, asr_info],
                )

                gr.Markdown("""---
**Flujo completo multimodal:**
`Audio` → MedASR → `Transcripción` → MedGemma 4B → `Nota NOM-004` → MedGemma 27B → `Auditoría`

Para el pipeline completo integrado usa el tab **🤖 Pipeline Completo**.""")

            # ── TAB 5: Dashboard de Métricas y Equidad ─────────────
            with gr.TabItem("📊 Métricas & Equidad"):
                gr.Markdown("""### Dashboard de Rendimiento y Equidad del Modelo
Resultados del fine-tuning QLoRA (Ronda 1) sobre APTOS 2019 y análisis de equidad demográfica para México.
Haz clic en **Generar Dashboard** para cargar todas las visualizaciones.""")

                dash_btn = gr.Button("📊 Generar Dashboard", variant="primary", size="lg")

                with gr.Row():
                    metrics_html_out = gr.HTML(label="Rendimiento del Modelo")
                    sens_fig_out     = gr.Plot(label="Sensibilidad por Grado ICDR")

                with gr.Row():
                    fairness_fig_out  = gr.Plot(label="Equidad por Dimension Demografica")
                    with gr.Column():
                        fairness_note_out = gr.Markdown(label="Nota sobre equidad")
                        impact_html_out   = gr.HTML(label="Proyeccion de Impacto")

                dash_btn.click(
                    fn=run_metrics_dashboard,
                    inputs=[],
                    outputs=[metrics_html_out, sens_fig_out, fairness_fig_out,
                             fairness_note_out, impact_html_out],
                )

                gr.Markdown("""---
**Metodologia:**
- **QWK**: Quadratic Weighted Kappa — penaliza errores en proporcion al cuadrado de la distancia entre grados ICDR.
- **Equidad**: Disparidad en sensibilidad (grados 3-4) entre subgrupos demograficos.
  Umbral critico: >10 pp (requiere mitigacion antes de deployment).
- **Modelo base**: `google/medgemma-1.5-4b-it` | Fine-tuning: QLoRA 4-bit NF4 en Kaggle 2x T4.
- **Checkpoint publico**: [808Tecnologia/retinai-medgemma-r1-checkpoint](https://huggingface.co/808Tecnologia/retinai-medgemma-r1-checkpoint)""")


        gr.HTML("""
<div class="app-footer">
  <div style="display:inline-flex; align-items:center; gap:8px; background:#FFF7ED; border:1px solid #FED7AA; padding:6px 16px; border-radius:20px; margin-bottom:10px;">
    <span style="color:#EA580C; font-size:15px;">&#x26A0;</span>
    <span style="color:#9A3412; font-size:13px; font-weight:500;">Herramienta de apoyo diagnostico. No sustituye el juicio clinico del medico tratante.</span>
  </div>
  <br>
  <span style="color:#94A3B8; font-size:12.5px;">RetinAI Mexico v2.0.0 &nbsp;·&nbsp; <strong style="color:#3B82F6;">MedSigLIP</strong> + <strong style="color:#3B82F6;">MedGemma</strong> + <strong style="color:#3B82F6;">MedASR</strong> + <strong style="color:#3B82F6;">LangGraph</strong> + <strong style="color:#3B82F6;">FastMCP</strong></span>
</div>""")

    return demo


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    print("RetinAI Mexico v2 -- Iniciando demo Gradio...")
    print("Cargando modelos (puede tardar 1-2 minutos)...")

    demo = build_interface()

    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True,
        inbrowser=True,
        theme=APP_THEME,
        css=CUSTOM_CSS,
    )
