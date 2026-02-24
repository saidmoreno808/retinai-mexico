"""
Servidor MCP de Auditoría Clínica para RetinAI México v2.

Herramientas disponibles:
  1. check_nom004_compliance     — Valida nota clínica vs NOM-004-SSA3-2012
  2. get_gpc_recommendation      — Consulta GPC-IMSS-171-09 (retinopatía diabética)
  3. generate_fhir_resource       — Genera recurso FHIR R4
  4. validate_prescription        — Valida prescripción médica (alertas de seguridad)

Uso:
  python src/mcp/clinical_audit_mcp.py     # Ejecuta el servidor MCP
  fastmcp run src/mcp/clinical_audit_mcp.py  # Alternativa con fastmcp CLI

Integración con Claude Code:
  Agregar en .claude/mcp_config.json:
  {
    "clinical-audit": {
      "command": "python",
      "args": ["src/mcp/clinical_audit_mcp.py"]
    }
  }
"""
import json
import sys
import os
from datetime import datetime
from typing import Optional, List, Dict, Any

# Agregar raíz del proyecto al path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

try:
    from fastmcp import FastMCP
except ImportError:
    raise ImportError(
        "fastmcp no instalado. Ejecutar: pip install fastmcp\n"
        "o: uv add fastmcp"
    )

from src.compliance.fhir_generator import FHIRGenerator

_fhir = FHIRGenerator()

# ─────────────────────────────────────────────
# CATÁLOGO CIE-10 LOCAL (ECNT relevantes México)
# Fuente: CIE-10-ES / IMSS Cuadro Básico
# ─────────────────────────────────────────────

_CIE10_CATALOG: Dict[str, str] = {
    # Retinopatía diabética
    "Z13.5":    "Examen de detección de enfermedades del ojo y oído",
    "E11.319":  "Retinopatía diabética no proliferativa leve, sin edema macular",
    "E11.329":  "Retinopatía diabética no proliferativa moderada, sin edema macular",
    "E11.339":  "Retinopatía diabética no proliferativa severa, sin edema macular",
    "E11.359":  "Retinopatía diabética proliferativa, sin complicaciones especificadas",
    "E11.311":  "Retinopatía diabética no proliferativa leve, con edema macular",
    "E11.3211": "Retinopatía diabética moderada, con edema macular central",
    # Diabetes mellitus
    "E11.9":    "Diabetes mellitus tipo 2 sin complicaciones",
    "E11.65":   "Diabetes mellitus tipo 2 con hiperglucemia",
    "E11.649":  "Diabetes mellitus tipo 2 con hipoglucemia sin coma",
    "E11.0":    "Diabetes mellitus tipo 2 con coma hiperosmolar",
    # Hipertensión
    "I10":      "Hipertensión esencial (primaria)",
    "I11.9":    "Enfermedad cardíaca hipertensiva sin insuficiencia cardíaca",
    "I13.10":   "Enfermedad cardiorrenal hipertensiva sin insuficiencia cardíaca",
    # Enfermedad renal crónica
    "N18.1":    "Enfermedad renal crónica, estadio 1",
    "N18.2":    "Enfermedad renal crónica, estadio 2 (leve)",
    "N18.3":    "Enfermedad renal crónica, estadio 3 (moderado)",
    "N18.4":    "Enfermedad renal crónica, estadio 4 (grave)",
    "N18.5":    "Enfermedad renal crónica, estadio 5",
    "N18.9":    "Enfermedad renal crónica, no especificada",
    # Obesidad
    "E66.9":    "Obesidad no especificada",
    "E66.01":   "Obesidad debida a exceso de calorías",
    # Otros
    "E78.5":    "Hiperlipidemia no especificada",
    "Z71.3":    "Consulta para instrucción y vigilancia dietética",
    "Z83.3":    "Historia familiar de diabetes mellitus",
}

_DR_GRADE_TO_CIE10: Dict[int, str] = {
    0: "Z13.5", 1: "E11.319", 2: "E11.329", 3: "E11.339", 4: "E11.359",
}

# ─────────────────────────────────────────────
# INSTANCIA DEL SERVIDOR
# ─────────────────────────────────────────────

mcp = FastMCP(
    name="RetinAI Clinical Audit",
    instructions="""
    Servidor MCP de auditoría clínica para RetinAI México v2.

    Proporciona herramientas para:
    - Validar notas clínicas contra NOM-004-SSA3-2012
    - Consultar Guías de Práctica Clínica del CENETEC/IMSS
    - Generar recursos FHIR R4 interoperables
    - Validar prescripciones médicas para seguridad del paciente

    Contexto normativo: México (IMSS, SSA, CENETEC)
    """,
)


# ─────────────────────────────────────────────
# BASE DE DATOS GPC (EN MEMORIA)
# Fuente: GPC-IMSS-171-09 Retinopatía Diabética
# ─────────────────────────────────────────────

_GPC_DATABASE: Dict[str, Any] = {
    "retinopatia_diabetica": {
        "codigo": "GPC-IMSS-171-09",
        "titulo": "Diagnóstico y Tratamiento de la Retinopatía Diabética",
        "version": "2009, actualización 2018",
        "criterios_diagnosticos": [
            "Clasificación ICDR (International Clinical Diabetic Retinopathy): Grados 0-4",
            "Grado 0: Sin RD — Sin anormalidades",
            "Grado 1: RD Leve — Sólo microaneurismas",
            "Grado 2: RD Moderada — Más que microaneurismas, menos que severa",
            "Grado 3: RD Severa — >20 hemorragias intraretinianas, dilatación venosa, IRMA",
            "Grado 4: RD Proliferativa — Neovascularización, hemorragia vítrea, DR traccional",
        ],
        "criterios_referencia": {
            "primer_nivel": "Grados 0-1: seguimiento en primer nivel. Grado 2: referencia programada.",
            "segundo_nivel": "Grados 2-3: oftalmología general. Evaluación para fotocoagulación.",
            "tercer_nivel": "Grado 4: cirugía vítreo-retina. Tratamiento anti-VEGF.",
        },
        "tratamiento": {
            "grado_0": "Control metabólico. HbA1c < 7%. TA < 130/80 mmHg. Tamizaje anual.",
            "grado_1": "Control metabólico intensificado. Seguimiento oftalmológico cada 6 meses.",
            "grado_2": "Referencia a oftalmología. Considerar fotocoagulación si progresa. Control glucémico estricto.",
            "grado_3": "Fotocoagulación láser panretiniana. Control metabólico urgente. Seguimiento mensual.",
            "grado_4": "Anti-VEGF intravítreo (bevacizumab/ranibizumab). Vitrectomía si indicada. Urgencia.",
        },
        "monitoreo": {
            "hba1c": "Cada 3 meses hasta < 7%, luego cada 6 meses",
            "tensión_arterial": "Cada consulta. Meta < 130/80 mmHg",
            "función_renal": "Creatinina y TFG anual",
            "fondo_de_ojo": "Anual en grado 0, semestral en grado 1, mensual en grado ≥2",
        },
        "medicamentos_clave": [
            "Metformina 850mg c/12h (primera línea, genérico obligatorio)",
            "Glibenclamida 5mg c/24h (segunda línea si HbA1c > 9%)",
            "Insulina NPH 0.3 UI/kg/día (si falla oral)",
            "Enalapril 10mg c/24h (nefroprotección, genérico)",
            "Atorvastatina 40mg c/24h (control lípidos, genérico)",
        ],
    },
    "diabetes_mellitus_tipo2": {
        "codigo": "GPC-IMSS-718-18",
        "titulo": "Diagnóstico y Tratamiento de la Diabetes Mellitus Tipo 2",
        "metas_glucemicas": {
            "hba1c": "< 7% (53 mmol/mol)",
            "glucosa_ayuno": "80-130 mg/dL",
            "glucosa_postprandial": "< 180 mg/dL",
        },
        "algoritmo_tratamiento": [
            "1. Cambio de estilo de vida + Metformina (si TFG > 30)",
            "2. Agregar segundo agente oral (sulfonilurea, iDPP4, iSGLT2)",
            "3. Insulinización si HbA1c > 10% o falla de doble terapia",
        ],
    },
    "hipertension_arterial": {
        "codigo": "GPC-IMSS-076-08",
        "titulo": "Diagnóstico y Tratamiento de la Hipertensión Arterial en el Adulto",
        "metas": {
            "general": "< 140/90 mmHg",
            "diabetico": "< 130/80 mmHg",
            "renal_cronico": "< 130/80 mmHg",
        },
        "primera_linea": [
            "IECA (enalapril, lisinopril) — especialmente en diabéticos y ERC",
            "ARA-II (losartán, valsartán) — si intolerancia a IECA",
            "Diurético tiazídico (hidroclorotiazida) — como complemento",
            "Bloqueador de calcio (amlodipino) — en angina o HTA sistólica aislada",
        ],
    },
}


# ─────────────────────────────────────────────
# HERRAMIENTA 1: CHECK NOM-004 COMPLIANCE
# ─────────────────────────────────────────────

@mcp.tool()
def check_nom004_compliance(clinical_note: dict) -> dict:
    """
    Valida una nota clínica contra NOM-004-SSA3-2012.

    Verifica la presencia y formato de todos los elementos obligatorios
    del expediente clínico según la norma oficial mexicana.

    Args:
        clinical_note: Diccionario con la nota clínica estructurada.
            Campos obligatorios esperados:
            - patient_name: Nombre completo del paciente
            - patient_age: Edad del paciente
            - patient_sex: Sexo (M/F)
            - consultation_date: Fecha de consulta (YYYY-MM-DD)
            - consultation_time: Hora de consulta (HH:MM)
            - clinical_history: Motivo, antecedentes, padecimiento actual
            - physical_exam: Exploración física completa
            - diagnosis: Diagnóstico con código CIE-10
            - treatment_plan: Plan de manejo y medicamentos
            - physician_signature: Nombre del médico
            - physician_cedula: Cédula profesional

    Returns:
        Diccionario con:
        - is_compliant: bool
        - score: float (0.0-1.0)
        - missing_elements: lista de campos faltantes
        - warnings: lista de campos recomendados ausentes
        - report: texto con reporte completo
        - recommendations: lista de acciones correctivas
    """
    from src.compliance.nom004_validator import NOM004Validator

    validator = NOM004Validator()
    result = validator.validate(clinical_note)
    report_text = validator.format_report(result)

    # Acciones correctivas específicas
    recommendations = []
    field_guidance = {
        "patient_name": "Incluir nombre completo (dos apellidos) del paciente.",
        "patient_age": "Registrar edad en años cumplidos o fecha de nacimiento.",
        "patient_sex": "Especificar sexo biológico: M (masculino) o F (femenino).",
        "consultation_date": "Formato: YYYY-MM-DD. Fecha del día de la consulta.",
        "consultation_time": "Formato: HH:MM (24h). Hora de inicio de la consulta.",
        "clinical_history": "Incluir: motivo de consulta, antecedentes heredofamiliares, antecedentes personales patológicos y no patológicos, padecimiento actual.",
        "physical_exam": "Incluir: somatometría (peso, talla, IMC), signos vitales (TA, FC, FR, Temp), exploración por aparatos y sistemas.",
        "diagnosis": "Incluir código CIE-10 y descripción. Ej: E11.329 - RD moderada.",
        "treatment_plan": "Especificar medicamentos con nombre genérico, dosis, vía y frecuencia. Incluir estudios solicitados y próxima cita.",
        "physician_signature": "Nombre completo del médico responsable.",
        "physician_cedula": "Número de cédula profesional emitida por la SEP.",
    }

    for field in result.missing_elements:
        guidance = field_guidance.get(field, f"Completar campo: {field}")
        recommendations.append(f"• {guidance}")

    # Validar código CIE-10 en el campo diagnosis
    cie10_validation: Dict[str, Any] = {}
    diagnosis_field = clinical_note.get("diagnosis", "")
    if diagnosis_field:
        cie10_code = diagnosis_field.split(" ")[0].strip().upper()
        if cie10_code in _CIE10_CATALOG:
            cie10_validation = {
                "code": cie10_code,
                "valid": True,
                "description": _CIE10_CATALOG[cie10_code],
            }
        else:
            cie10_validation = {
                "code": cie10_code,
                "valid": False,
                "message": f"Código '{cie10_code}' no encontrado en catálogo local. Verificar manualmente.",
                "suggestion": "Use validate_cie10_code para buscar el código correcto.",
            }
            recommendations.append(
                f"• Verificar código CIE-10 '{cie10_code}' — no está en el catálogo local."
            )

    return {
        "is_compliant": result.is_compliant,
        "score": round(result.score, 4),
        "score_percentage": f"{result.score * 100:.1f}%",
        "missing_elements": result.missing_elements,
        "missing_count": len(result.missing_elements),
        "warnings": result.warnings,
        "cie10_validation": cie10_validation,
        "report": report_text,
        "recommendations": recommendations,
        "norm": "NOM-004-SSA3-2012",
        "evaluated_at": datetime.now().isoformat(),
    }


# ─────────────────────────────────────────────
# HERRAMIENTA 2: GET GPC RECOMMENDATION
# ─────────────────────────────────────────────

@mcp.tool()
def get_gpc_recommendation(
    condition: str,
    dr_grade: Optional[int] = None,
    age: Optional[int] = None,
    sex: Optional[str] = None,
    hba1c: Optional[float] = None,
    ta_sistolica: Optional[int] = None,
) -> dict:
    """
    Consulta las Guías de Práctica Clínica (GPC) del CENETEC/IMSS.

    Proporciona recomendaciones basadas en evidencia para el manejo
    de enfermedades crónicas no transmisibles en México.

    Args:
        condition: Condición clínica. Opciones:
            - "retinopatia_diabetica"
            - "diabetes_mellitus_tipo2"
            - "hipertension_arterial"
        dr_grade: Grado de retinopatía diabética (0-4, ICDR). Requerido para RD.
        age: Edad del paciente en años.
        sex: Sexo del paciente (M/F).
        hba1c: Hemoglobina glucosilada (%). Para guiar intensidad del tratamiento.
        ta_sistolica: Tensión arterial sistólica (mmHg). Para evaluar control.

    Returns:
        Diccionario con:
        - condition: condición consultada
        - gpc_code: código de la GPC aplicada
        - recommendations: lista de recomendaciones
        - treatment: plan de tratamiento sugerido
        - referral_criteria: criterios de referencia
        - monitoring: parámetros de seguimiento
        - urgency: nivel de urgencia (verde/amarillo/rojo)
    """
    # Normalizar condición
    condition_lower = condition.lower().replace(" ", "_").replace("-", "_")
    condition_map = {
        "retinopatia_diabetica": "retinopatia_diabetica",
        "retinopatia": "retinopatia_diabetica",
        "diabetic_retinopathy": "retinopatia_diabetica",
        "dr": "retinopatia_diabetica",
        "diabetes_mellitus_tipo2": "diabetes_mellitus_tipo2",
        "diabetes": "diabetes_mellitus_tipo2",
        "dm2": "diabetes_mellitus_tipo2",
        "hipertension_arterial": "hipertension_arterial",
        "hipertension": "hipertension_arterial",
        "hta": "hipertension_arterial",
    }
    key = condition_map.get(condition_lower)

    if not key or key not in _GPC_DATABASE:
        available = list(_GPC_DATABASE.keys())
        return {
            "error": f"Condición '{condition}' no encontrada.",
            "available_conditions": available,
            "suggestion": "Use una de las condiciones disponibles.",
        }

    gpc = _GPC_DATABASE[key]
    result: Dict[str, Any] = {
        "condition": condition,
        "gpc_code": gpc.get("codigo", "N/D"),
        "gpc_title": gpc.get("titulo", ""),
        "version": gpc.get("version", ""),
        "source": "CENETEC/IMSS — cenetec.salud.gob.mx",
        "evaluated_at": datetime.now().isoformat(),
    }

    # Recomendaciones específicas para RD
    if key == "retinopatia_diabetica":
        result["diagnostic_criteria"] = gpc["criterios_diagnosticos"]
        result["referral_criteria"] = gpc["criterios_referencia"]
        result["key_medications"] = gpc["medicamentos_clave"]
        result["monitoring"] = gpc["monitoreo"]

        if dr_grade is not None and 0 <= dr_grade <= 4:
            grade_key = f"grado_{dr_grade}"
            result["treatment_recommendation"] = gpc["tratamiento"].get(grade_key, "Consultar GPC completa")

            # Urgencia según grado
            urgency_map = {0: "verde", 1: "verde", 2: "amarillo", 3: "rojo", 4: "rojo"}
            result["urgency"] = urgency_map[dr_grade]
            result["urgency_description"] = {
                "verde": "Seguimiento en primer nivel de atención.",
                "amarillo": "Referencia programada a oftalmología (< 4 semanas).",
                "rojo": "Referencia urgente o inmediata a especialidad.",
            }[urgency_map[dr_grade]]
        else:
            result["treatment_recommendation"] = gpc["tratamiento"]
            result["urgency"] = "por_determinar"

        # Ajuste por HbA1c
        if hba1c is not None:
            if hba1c > 9:
                result["hba1c_alert"] = (
                    f"HbA1c = {hba1c}% (DESCONTROLADO). Intensificar tratamiento. "
                    "Considerar insulinización urgente."
                )
            elif hba1c > 7:
                result["hba1c_alert"] = (
                    f"HbA1c = {hba1c}% (NO EN META). Ajustar esquema farmacológico. "
                    "Meta: < 7% según GPC-IMSS-718-18."
                )
            else:
                result["hba1c_alert"] = f"HbA1c = {hba1c}% ✅ En meta (< 7%)."

    elif key == "diabetes_mellitus_tipo2":
        result["glycemic_goals"] = gpc["metas_glucemicas"]
        result["treatment_algorithm"] = gpc["algoritmo_tratamiento"]

        if hba1c is not None:
            if hba1c > 10:
                result["recommendation"] = "HbA1c > 10%: Considerar insulinización inmediata."
            elif hba1c > 7:
                result["recommendation"] = "HbA1c entre 7-10%: Intensificar terapia oral."
            else:
                result["recommendation"] = "HbA1c en meta. Mantener tratamiento actual."

    elif key == "hipertension_arterial":
        result["targets"] = gpc["metas"]
        result["first_line_treatment"] = gpc["primera_linea"]

        if ta_sistolica is not None:
            if ta_sistolica >= 180:
                result["bp_alert"] = f"TA = {ta_sistolica} mmHg — CRISIS HIPERTENSIVA. Manejo urgente."
                result["urgency"] = "rojo"
            elif ta_sistolica >= 160:
                result["bp_alert"] = f"TA = {ta_sistolica} mmHg — HTA severa. Ajustar medicación hoy."
                result["urgency"] = "amarillo"
            elif ta_sistolica >= 140:
                result["bp_alert"] = f"TA = {ta_sistolica} mmHg — HTA estadio 1. Optimizar control."
                result["urgency"] = "amarillo"
            else:
                result["bp_alert"] = f"TA = {ta_sistolica} mmHg ✅ En meta."
                result["urgency"] = "verde"

    return result


# ─────────────────────────────────────────────
# HERRAMIENTA 3: GENERATE FHIR RESOURCE
# ─────────────────────────────────────────────

@mcp.tool()
def generate_fhir_resource(
    resource_type: str,
    patient_name: str,
    patient_id: str,
    curp: Optional[str] = None,
    dr_grade: Optional[int] = None,
    dr_confidence: Optional[float] = None,
    triage_level: Optional[str] = None,
    diagnosis_cie10: Optional[str] = None,
    triage_recommendation: Optional[str] = None,
    requires_referral: bool = False,
) -> dict:
    """
    Genera recursos FHIR R4 para interoperabilidad clínica.

    Soporta los recursos más utilizados en el flujo de RetinAI:
    Patient, Observation (tamizaje DR), y ServiceRequest (referencia).

    Args:
        resource_type: Tipo de recurso FHIR. Opciones:
            - "Patient": Datos demográficos del paciente
            - "Observation": Resultado de tamizaje de RD
            - "ServiceRequest": Orden de referencia a especialidad
            - "Bundle": Paquete completo con todos los recursos
        patient_name: Nombre completo del paciente.
        patient_id: Identificador único del paciente en el sistema.
        curp: CURP del paciente (18 caracteres).
        dr_grade: Grado de RD (0-4). Requerido para Observation.
        dr_confidence: Confianza del modelo (0.0-1.0).
        triage_level: Nivel de triaje (verde/amarillo/rojo).
        diagnosis_cie10: Código y texto del diagnóstico CIE-10.
        triage_recommendation: Texto de la recomendación clínica.
        requires_referral: Si True, incluye ServiceRequest en Bundle.

    Returns:
        Recurso FHIR R4 en formato JSON (dict).
    """
    now = datetime.now().isoformat()
    rt = resource_type.strip().capitalize()

    # Construir estado mínimo para el generador centralizado
    state = {
        "patient_id":        patient_id,
        "curp":              curp,
        "patient_name":      patient_name,
        "dr_grade":          dr_grade,
        "dr_confidence":     dr_confidence or 0.0,
        "triage_level":      triage_level,
        "diagnosis_cie10":   diagnosis_cie10,
        "triage_recommendation": triage_recommendation,
        "requires_referral": requires_referral,
    }

    if rt == "Patient":
        resource = _fhir.build_patient(patient_id, curp, patient_name)

    elif rt == "Observation":
        resource = _fhir.build_dr_observation(
            patient_id=patient_id,
            dr_grade=dr_grade if dr_grade is not None else 0,
            confidence=dr_confidence or 0.0,
            triage_level=triage_level,
        )

    elif rt == "Servicerequest":
        resource = _fhir.build_referral_service_request(
            patient_id=patient_id,
            triage_level=triage_level or "verde",
            diagnosis_cie10=diagnosis_cie10,
            recommendation=triage_recommendation,
        )

    elif rt == "Bundle":
        resource = _fhir.build_complete_bundle(state)

    else:
        return {
            "error": f"resource_type '{resource_type}' no soportado.",
            "supported_types": ["Patient", "Observation", "ServiceRequest", "Bundle"],
        }

    return {
        "success": True,
        "resource_type": rt,
        "fhir_version": "R4",
        "resource": resource,
        "generated_by": "RetinAI México v2",
        "generated_at": now,
    }


# ─────────────────────────────────────────────
# HERRAMIENTA 4: VALIDATE PRESCRIPTION
# ─────────────────────────────────────────────

@mcp.tool()
def validate_prescription(
    medications: List[str],
    age: int,
    weight_kg: Optional[float] = None,
    diagnoses: Optional[List[str]] = None,
    tfg: Optional[float] = None,
    sex: Optional[str] = None,
) -> dict:
    """
    Valida una prescripción médica y genera alertas de seguridad.

    Verifica interacciones, contraindicaciones, ajustes de dosis,
    y uso de genéricos según normativa del sector público mexicano.

    Args:
        medications: Lista de medicamentos con dosis y frecuencia.
            Ejemplo: ["Metformina 850mg c/12h", "Enalapril 10mg c/24h"]
        age: Edad del paciente en años.
        weight_kg: Peso en kilogramos. Requerido para cálculo de dosis.
        diagnoses: Lista de diagnósticos activos (texto libre o CIE-10).
        tfg: Tasa de Filtración Glomerular (mL/min/1.73m²). Crítico para Metformina.
        sex: Sexo del paciente (M/F).

    Returns:
        Diccionario con:
        - is_safe: bool — True si no hay alertas críticas
        - alerts: lista de alertas de seguridad (críticas y advertencias)
        - recommendations: sugerencias para optimizar prescripción
        - generic_compliance: cumplimiento con política de genéricos
    """
    alerts = []
    recommendations = []
    generic_violations = []

    # Normalizar medicamentos a minúsculas
    meds_lower = [m.lower() for m in medications]

    # ── Verificaciones por medicamento ────────────────────────────────

    # Metformina — verificar TFG (contraindicada TFG < 30)
    has_metformina = any("metformina" in m for m in meds_lower)
    if has_metformina:
        if tfg is not None:
            if tfg < 30:
                alerts.append({
                    "severity": "CRÍTICO",
                    "medication": "Metformina",
                    "message": f"CONTRAINDICADA: TFG = {tfg} mL/min/1.73m² (< 30). Riesgo de acidosis láctica.",
                    "action": "SUSPENDER METFORMINA INMEDIATAMENTE. Cambiar a insulina.",
                })
            elif tfg < 45:
                alerts.append({
                    "severity": "ADVERTENCIA",
                    "medication": "Metformina",
                    "message": f"TFG = {tfg} mL/min/1.73m² (30-45). Reducir dosis a máx 500mg c/12h.",
                    "action": "Ajustar dosis. Monitorear función renal cada 3 meses.",
                })
            elif tfg < 60:
                alerts.append({
                    "severity": "PRECAUCIÓN",
                    "medication": "Metformina",
                    "message": f"TFG = {tfg} mL/min/1.73m² (45-60). Usar con precaución.",
                    "action": "Monitorear función renal cada 6 meses.",
                })

    # Glibenclamida — riesgo en adultos mayores (hipoglucemia)
    has_glibenclamida = any("glibenclamida" in m for m in meds_lower)
    if has_glibenclamida and age >= 65:
        alerts.append({
            "severity": "ADVERTENCIA",
            "medication": "Glibenclamida",
            "message": f"Paciente de {age} años: Alto riesgo de hipoglucemia severa en adulto mayor.",
            "action": "Considerar cambio a Glipizida o iDPP4 (menor riesgo de hipoglucemia).",
        })
    if has_glibenclamida and tfg and tfg < 45:
        alerts.append({
            "severity": "ADVERTENCIA",
            "medication": "Glibenclamida",
            "message": f"TFG = {tfg}: Acumulación de metabolitos activos con riesgo de hipoglucemia prolongada.",
            "action": "Considerar cambio a Glipizida.",
        })

    # IECA — verificar potasio/TFG si disponible
    has_ieca = any(drug in m for m in meds_lower for drug in ["enalapril", "lisinopril", "captopril", "ramipril"])
    if has_ieca and tfg and tfg < 15:
        alerts.append({
            "severity": "ADVERTENCIA",
            "medication": "IECA",
            "message": f"TFG = {tfg} (ERC estadio 5): Los IECA pueden ser perjudiciales en ERC terminal.",
            "action": "Consultar nefrología antes de continuar.",
        })

    # Verificar genéricos (obligatorio sector público México)
    brand_names = {
        "glucophage": "Metformina",
        "lantus": "Insulina glargina",
        "victoza": "Liraglutida",
        "jardiance": "Empagliflozina",
        "januvia": "Sitagliptina",
        "avandia": "Rosiglitazona",
        "amaryl": "Glimepirida",
    }
    for med in meds_lower:
        for brand, generic in brand_names.items():
            if brand in med:
                generic_violations.append({
                    "brand": brand.capitalize(),
                    "generic": generic,
                    "message": f"Usar nombre genérico '{generic}' en lugar de marca comercial '{brand.capitalize()}'.",
                })
                recommendations.append(f"Cambiar '{brand.capitalize()}' → '{generic}' (obligatorio sector público)")

    # Duplicidad terapéutica
    if has_metformina and has_glibenclamida:
        # Válido en DM2, pero verificar
        recommendations.append("Metformina + Glibenclamida: Combinación válida. Monitorear hipoglucemia.")

    # Recomendaciones generales
    if age >= 65:
        recommendations.append(
            "Adulto mayor: Revisar lista completa de medicamentos (Beers Criteria). "
            "Reducir polifarmacia si es posible."
        )

    if not recommendations and not alerts:
        recommendations.append(
            "Prescripción sin alertas identificadas. Continuar con monitoreo habitual."
        )

    is_safe = not any(a["severity"] == "CRÍTICO" for a in alerts)

    return {
        "is_safe": is_safe,
        "alert_count": len(alerts),
        "critical_alerts": [a for a in alerts if a["severity"] == "CRÍTICO"],
        "warning_alerts": [a for a in alerts if a["severity"] in ("ADVERTENCIA", "PRECAUCIÓN")],
        "recommendations": recommendations,
        "generic_compliance": {
            "is_compliant": len(generic_violations) == 0,
            "violations": generic_violations,
            "note": "Uso de genéricos obligatorio en IMSS/ISSSTE/SSA (Ley General de Salud Art. 376 bis)",
        },
        "patient_context": {
            "age": age,
            "weight_kg": weight_kg,
            "tfg": tfg,
            "sex": sex,
        },
        "medications_reviewed": medications,
        "evaluated_at": datetime.now().isoformat(),
        "source": "RetinAI México v2 — Basado en GPC-IMSS, COFEPRIS, Cuadro Básico IMSS",
    }


# ─────────────────────────────────────────────
# HERRAMIENTA 5: VALIDATE CIE-10 CODE
# ─────────────────────────────────────────────

@mcp.tool()
def validate_cie10_code(
    code: str,
    dr_grade: Optional[int] = None,
    suggest_for_condition: Optional[str] = None,
) -> dict:
    """
    Valida un código CIE-10 contra el catálogo local de ECNT (México).

    Previene alucinaciones del LLM: verifica que el código exista y sea
    coherente con el contexto clínico (grado DR, condición) antes de
    incluirlo en la nota clínica o el paquete FHIR.

    Args:
        code: Código CIE-10 a validar. Ej: "E11.329", "I10", "Z13.5".
              Acepta formato con descripción: "E11.329 - RD moderada".
        dr_grade: Grado DR detectado (0-4). Si se proporciona, verifica
                  coherencia del código con el grado.
        suggest_for_condition: Texto libre de condición para sugerir códigos.
                               Ej: "retinopatia moderada", "hipertension".

    Returns:
        Diccionario con:
        - valid: bool — True si el código existe en el catálogo
        - code: código normalizado (sin descripción)
        - description: descripción oficial del código
        - coherent_with_dr_grade: bool — coherencia con grado DR (si se proporcionó)
        - canonical_code: código canónico para el grado DR (si se proporcionó)
        - suggestions: lista de códigos sugeridos por condición (si se proporcionó)
        - catalog_size: número de códigos en el catálogo local
    """
    # Normalizar código (puede venir con descripción: "E11.329 - texto")
    normalized = code.strip().split(" ")[0].upper() if code else ""

    result: Dict[str, Any] = {
        "input_code": code,
        "code": normalized,
        "catalog_size": len(_CIE10_CATALOG),
        "catalog_source": "CIE-10-ES / IMSS Cuadro Básico (catálogo local RetinAI)",
        "evaluated_at": datetime.now().isoformat(),
    }

    # Validación principal
    if normalized in _CIE10_CATALOG:
        result["valid"] = True
        result["description"] = _CIE10_CATALOG[normalized]
        result["full_entry"] = f"{normalized} - {_CIE10_CATALOG[normalized]}"
    else:
        result["valid"] = False
        result["description"] = None
        result["message"] = (
            f"Código '{normalized}' no encontrado en el catálogo local. "
            "Puede ser válido en CIE-10 completo — verificar en cie10.facmed.unam.mx"
        )

    # Coherencia con grado DR
    if dr_grade is not None and 0 <= dr_grade <= 4:
        canonical = _DR_GRADE_TO_CIE10[dr_grade]
        result["canonical_code_for_dr_grade"] = canonical
        result["canonical_description"] = _CIE10_CATALOG[canonical]
        result["coherent_with_dr_grade"] = (normalized == canonical)
        if not result["coherent_with_dr_grade"] and result["valid"]:
            result["coherence_warning"] = (
                f"Código '{normalized}' no corresponde al grado DR {dr_grade}. "
                f"Código canónico: '{canonical}' — {_CIE10_CATALOG[canonical]}"
            )

    # Sugerencias por condición (búsqueda en descripción)
    if suggest_for_condition:
        query = suggest_for_condition.lower()
        keywords = query.split()
        suggestions = []
        for cat_code, cat_desc in _CIE10_CATALOG.items():
            desc_lower = cat_desc.lower()
            if any(kw in desc_lower or kw in cat_code.lower() for kw in keywords):
                suggestions.append({
                    "code": cat_code,
                    "description": cat_desc,
                    "full": f"{cat_code} - {cat_desc}",
                })
        result["suggestions"] = suggestions[:8]  # max 8 sugerencias
        result["suggestion_query"] = suggest_for_condition

    return result


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print("🔧 RetinAI Clinical Audit MCP Server")
    print("=" * 50)
    print("Herramientas disponibles:")
    print("  1. check_nom004_compliance  (+ validacion CIE-10 integrada)")
    print("  2. get_gpc_recommendation")
    print("  3. generate_fhir_resource")
    print("  4. validate_prescription")
    print("  5. validate_cie10_code      (catalogo ECNT Mexico)")
    print("=" * 50)
    mcp.run()
