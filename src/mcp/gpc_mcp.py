"""
Servidor MCP de Guias de Practica Clinica (GPC) — RetinAI México v2.

Expone un servidor FastMCP con herramientas para consultar las GPC del CENETEC
relevantes para ECNT (retinopatia diabetica, diabetes, hipertension, obesidad,
ERC), facilitando la auditoria clinica automatizada por MedGemma 27B.

Herramientas disponibles:
    - get_gpc_algorithm: Devuelve el algoritmo de manejo de una GPC
    - get_referral_criteria: Criterios de referencia a segundo nivel
    - check_medication_compliance: Verifica adherencia a tratamiento GPC
    - get_monitoring_schedule: Frecuencia de seguimiento segun GPC
    - list_available_gpcs: Lista las GPCs disponibles en el servidor

Ejecutar en modo standalone:
    python -m src.mcp.gpc_mcp

Uso como cliente MCP:
    from fastmcp import Client
    async with Client("src.mcp.gpc_mcp:mcp") as client:
        result = await client.call_tool("get_gpc_algorithm", {"condition": "retinopatia_diabetica"})
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

try:
    from fastmcp import FastMCP
except ImportError:
    FastMCP = None  # type: ignore

# ─────────────────────────────────────────────────────────────────────────────
# Base de datos GPC embebida (extracto estructurado de CENETEC)
# ─────────────────────────────────────────────────────────────────────────────

_GPC_DATABASE: Dict[str, Dict[str, Any]] = {
    "retinopatia_diabetica": {
        "codigo": "GPC-IMSS-RD-2018",
        "titulo": "Deteccion y Tratamiento de la Retinopatia Diabetica",
        "organismo": "CENETEC / IMSS",
        "poblacion": "Adultos con diabetes mellitus tipo 1 o tipo 2",
        "algoritmo": {
            "screening": [
                "Realizar fondo de ojo al diagnostico de DM2",
                "Repetir anualmente si RD no detectable",
                "Repetir cada 6 meses si RD leve",
                "Referir a oftalmologia si RD moderada o mayor",
                "Referir URGENTE si RD severa o proliferativa",
            ],
            "tratamiento": {
                "grado_0": "Control glucemico y TA. Seguimiento anual.",
                "grado_1": "Optimizar control glucemico y TA. Seguimiento 6-12 meses.",
                "grado_2": "Referencia a oftalmologia. Pan-fotocoagulacion si edema macular.",
                "grado_3": "Referencia urgente a retinologia. Pan-fotocoagulacion.",
                "grado_4": "Cirugia vitreoretiniana + pan-fotocoagulacion. Urgencia oftalmologica.",
            },
        },
        "criterios_referencia_1_a_2": [
            "RD grado 2 (moderada) o mayor en fondo de ojo",
            "Edema macular clinicamente significativo",
            "Hemorragias prerretinianas o vitreas",
            "Neovascularizacion del disco o de la retina",
            "Disminucion de agudeza visual > 2 lineas sin causa refractiva",
        ],
        "criterios_referencia_urgente": [
            "RD proliferativa (grado 4)",
            "Desprendimiento de retina",
            "Hemorragia vitrea aguda",
            "RD severa (grado 3) bilateral",
        ],
        "medicamentos_primera_linea": [
            "metformina (DM2 base)",
            "insulina glargina (si HbA1c > 9%)",
            "enalapril o losartan (si proteinuria)",
        ],
        "metas_terapeuticas": {
            "HbA1c": "< 7.0% (< 8% en >70 años o comorbilidades)",
            "TA": "< 130/80 mmHg",
            "LDL": "< 100 mg/dL (< 70 si ECV establecida)",
        },
        "monitoreo": {
            "fondo_de_ojo": "Anual (grado 0) / 6 meses (grado 1) / cada visita (grado >= 2)",
            "HbA1c": "Cada 3 meses hasta meta, luego cada 6 meses",
            "TA": "En cada consulta",
            "creatinina_egfr": "Anual",
            "microalbuminuria": "Anual",
        },
        "cie10_principales": ["H36.0", "E11.3", "E10.3"],
    },

    "diabetes_mellitus_t2": {
        "codigo": "GPC-IMSS-718-18",
        "titulo": "Diagnostico y Tratamiento de Diabetes Mellitus Tipo 2",
        "organismo": "CENETEC / IMSS",
        "poblacion": "Adultos >=18 anos con DM2",
        "algoritmo": {
            "diagnostico": [
                "Glucosa en ayuno >= 126 mg/dL en 2 ocasiones",
                "Glucosa 2h postcarga >= 200 mg/dL",
                "HbA1c >= 6.5%",
                "Glucosa al azar >= 200 mg/dL + sintomas clasicos",
            ],
            "tratamiento_escalonado": [
                "Paso 1: Cambios en estilo de vida + metformina",
                "Paso 2: + sulfonilurea o iSGLT2 o iDPP4 segun perfil",
                "Paso 3: + insulina basal si HbA1c > 8.5% o sintomas",
                "Paso 4: Insulinizacion intensiva",
            ],
        },
        "criterios_referencia_1_a_2": [
            "HbA1c > 9% pese a tratamiento optimizado",
            "Hipoglucemias graves o frecuentes",
            "Presencia de complicaciones (nefropatia, neuropatia, RD moderada)",
            "Embarazo",
            "DM1 sospechada",
        ],
        "criterios_referencia_urgente": [
            "Cetoacidosis diabetica (glucosa >250 + cetonas + acidosis)",
            "Estado hiperosmolar no cetotico",
            "Hipoglucemia severa con alteracion del estado de consciencia",
        ],
        "medicamentos_primera_linea": [
            "metformina 500-2000 mg/dia (con alimentos)",
            "glibenclamida 2.5-20 mg/dia (si no tolera metformina)",
            "insulina NPH o glargina (si HbA1c > 8.5%)",
        ],
        "metas_terapeuticas": {
            "HbA1c": "< 7.0%",
            "glucosa_ayuno": "80-130 mg/dL",
            "glucosa_postprandial": "< 180 mg/dL",
            "TA": "< 130/80 mmHg",
            "peso": "Reducir 5-10% si sobrepeso",
        },
        "monitoreo": {
            "HbA1c": "Cada 3 meses hasta meta, luego cada 6 meses",
            "glucosa_capilar": "En ayuno y 2h postprandial diario (si insulina)",
            "peso_IMC": "Cada consulta",
            "fondo_de_ojo": "Anual",
            "pie_diabetico": "Cada consulta",
            "creatinina_egfr": "Anual",
        },
        "cie10_principales": ["E11", "E11.9", "E11.65"],
    },

    "hipertension_arterial": {
        "codigo": "GPC-IMSS-076-08",
        "titulo": "Diagnostico y Tratamiento de la Hipertension Arterial en el Adulto",
        "organismo": "CENETEC / IMSS",
        "poblacion": "Adultos >= 18 anos",
        "algoritmo": {
            "clasificacion": {
                "normal": "< 120/80 mmHg",
                "elevada": "120-129 / < 80 mmHg",
                "estadio_1": "130-139 / 80-89 mmHg",
                "estadio_2": ">= 140 / >= 90 mmHg",
                "crisis_hipertensiva": ">= 180 / >= 120 mmHg",
            },
            "tratamiento_escalonado": [
                "Estadio 1: Cambios estilo de vida +/- farmacoterapia segun riesgo",
                "Estadio 2: IECA o ARA-II + tiazida o BCC",
                "Resistente (3+ farmacos): Añadir espironolactona",
            ],
        },
        "criterios_referencia_1_a_2": [
            "TA >= 160/100 persistente pese a 3 farmacos",
            "Sospecha de HTA secundaria",
            "Lesion de organo blanco (creatinina >1.5, proteinuria, hipertrofia VI)",
            "Embarazo con HTA",
        ],
        "criterios_referencia_urgente": [
            "Crisis hipertensiva (>= 180/120) con lesion aguda de organo",
            "Encefalopatia hipertensiva",
            "EVC agudo",
            "Sindrome coronario agudo",
            "Edema agudo pulmonar",
        ],
        "medicamentos_primera_linea": [
            "enalapril 5-40 mg/dia (IECA — primera linea si DM o ERC)",
            "losartan 25-100 mg/dia (ARA-II — alternativa a IECA)",
            "amlodipino 5-10 mg/dia (BCC — util en angina o en combinacion)",
            "hidroclorotiazida 12.5-25 mg/dia (tiazida — util en sobrecarga volumetrica)",
        ],
        "metas_terapeuticas": {
            "TA_general": "< 130/80 mmHg",
            "TA_mayor_65": "< 130/80 mmHg (si tolera)",
            "TA_ERC": "< 130/80 mmHg",
            "TA_embarazo": "< 140/90 mmHg",
        },
        "monitoreo": {
            "TA": "En cada consulta (al menos cada 3-6 meses si controlado)",
            "creatinina_potasio": "Al inicio IECA/ARA-II y anual",
            "ECG": "Al diagnostico y si sintomas",
            "sodio_orina": "Si sospecha de ingesta sal excesiva",
        },
        "cie10_principales": ["I10", "I10.0", "I11", "I13"],
    },

    "enfermedad_renal_cronica": {
        "codigo": "GPC-IMSS-ERC-2019",
        "titulo": "Prevencion, Diagnostico y Tratamiento de la Enfermedad Renal Cronica",
        "organismo": "CENETEC / IMSS",
        "poblacion": "Adultos con factores de riesgo (DM, HTA, obesidad, historia familiar)",
        "algoritmo": {
            "estadios_kdigo": {
                "G1": "TFG >= 90 mL/min (normal, con marcador daño)",
                "G2": "TFG 60-89 mL/min (leve)",
                "G3a": "TFG 45-59 mL/min (leve-moderada)",
                "G3b": "TFG 30-44 mL/min (moderada-severa)",
                "G4": "TFG 15-29 mL/min (severa)",
                "G5": "TFG < 15 mL/min (falla renal)",
            },
            "tratamiento": [
                "Control estricto de TA (IECA/ARA-II como primera linea)",
                "Control glucemico (HbA1c < 7% sin hipoglucemia)",
                "Restriccion proteica 0.8 g/kg/dia en G3-G4",
                "Evitar AINEs y medios de contraste yodados",
                "Preparacion para TRS en G4 (dialisis o trasplante)",
            ],
        },
        "criterios_referencia_1_a_2": [
            "TFG < 45 mL/min (G3b) para valoracion nefrologia",
            "Proteinuria > 300 mg/g en 2 muestras",
            "Progression rapida (perdida > 5 mL/min/año)",
            "Hematuria glomerular",
            "HTA refractaria + ERC",
        ],
        "criterios_referencia_urgente": [
            "TFG < 15 mL/min con sintomas uremicos",
            "Hiperpotasemia > 6 mEq/L",
            "Sobrecarga hidrica con falla cardiaca",
            "Acidosis metabolica severa (pH < 7.2)",
        ],
        "medicamentos_primera_linea": [
            "enalapril o losartan (reduccion proteinuria)",
            "furosemida (si sobrecarga volumetrica)",
            "bicarbonato de sodio (si acidosis)",
            "eritropoyetina (si Hb < 10 g/dL)",
            "carbonato de calcio (quelante de fosforo en G3b+)",
        ],
        "metas_terapeuticas": {
            "TA": "< 130/80 mmHg",
            "proteinuria": "< 0.5 g/dia",
            "HbA1c": "< 7.0% (con precaucion en G4-G5)",
            "hemoglobina": "10-12 g/dL",
            "fosforo": "2.7-4.6 mg/dL",
        },
        "monitoreo": {
            "creatinina_egfr": "Cada 3 meses en G3, mensual en G4-G5",
            "electrolitos": "Cada 3-6 meses",
            "hemograma": "Cada 6 meses",
            "microalbuminuria": "Anual si G1-G2",
        },
        "cie10_principales": ["N18", "N18.3", "N18.4", "N18.5", "N18.6"],
    },

    "obesidad": {
        "codigo": "GPC-IMSS-OBE-2019",
        "titulo": "Prevencion, Diagnostico y Tratamiento del Sobrepeso y Obesidad en Adultos",
        "organismo": "CENETEC / IMSS",
        "poblacion": "Adultos >= 18 anos con IMC >= 25 kg/m²",
        "algoritmo": {
            "clasificacion_imc": {
                "sobrepeso": "25.0 - 29.9 kg/m²",
                "obesidad_I": "30.0 - 34.9 kg/m²",
                "obesidad_II": "35.0 - 39.9 kg/m²",
                "obesidad_III": ">= 40 kg/m²",
            },
            "tratamiento": [
                "Cambios estilo de vida: dieta hipocalorica (-500-750 kcal/dia) + actividad fisica 150 min/semana",
                "Si IMC >= 30 + comorbilidades: Farmacoterapia (orlistat)",
                "Si IMC >= 35 + comorbilidades o IMC >= 40: Cirugia bariatrica",
            ],
        },
        "criterios_referencia_1_a_2": [
            "IMC >= 35 con comorbilidades para evaluacion cirugia bariatrica",
            "Obesidad refractaria pese a tratamiento intensivo 6 meses",
            "Sospecha de causa secundaria (hipotiroidismo, Cushing)",
        ],
        "criterios_referencia_urgente": [
            "Crisis hiperglucemia con IMC muy elevado",
            "Apnea del sueno severa con hipoventilacion",
        ],
        "medicamentos_primera_linea": [
            "orlistat 120 mg 3 veces al dia con comidas (inhibidor lipasa)",
            "metformina (si DM2 asociada)",
        ],
        "metas_terapeuticas": {
            "perdida_peso": ">= 5% en 3-6 meses",
            "IMC_objetivo": "< 25 kg/m² (meta ideal) / < 30 kg/m² (meta realista)",
            "cintura_H": "< 90 cm",
            "cintura_M": "< 80 cm",
        },
        "monitoreo": {
            "peso_IMC": "Cada consulta",
            "circunferencia_cintura": "Cada 3 meses",
            "glucosa_lipidos": "Cada 6 meses",
            "TA": "Cada consulta",
        },
        "cie10_principales": ["E66", "E66.0", "E66.9", "Z68"],
    },
}


# ─────────────────────────────────────────────────────────────────────────────
# Servidor FastMCP
# ─────────────────────────────────────────────────────────────────────────────

if FastMCP is not None:
    mcp = FastMCP(
        "GPC-CENETEC",
        instructions=(
            "Servidor de Guias de Practica Clinica del CENETEC para auditoria automatizada. "
            "Consulta algoritmos, criterios de referencia y medicamentos de primera linea "
            "para retinopatia diabetica, DM2, HTA, ERC y obesidad."
        ),
    )

    @mcp.tool()
    def list_available_gpcs() -> Dict[str, Any]:
        """
        Lista las GPCs disponibles en el servidor con sus codigos y titulos.

        Returns:
            Diccionario con id, codigo, titulo y condicion de cada GPC.
        """
        result = {}
        for key, gpc in _GPC_DATABASE.items():
            result[key] = {
                "codigo": gpc["codigo"],
                "titulo": gpc["titulo"],
                "organismo": gpc["organismo"],
                "cie10": gpc.get("cie10_principales", []),
            }
        return result

    @mcp.tool()
    def get_gpc_algorithm(
        condition: str,
        section: str = "all",
    ) -> Dict[str, Any]:
        """
        Devuelve el algoritmo de manejo de una GPC segun condicion clinica.

        Args:
            condition: Clave de la condicion (e.g. "retinopatia_diabetica",
                       "diabetes_mellitus_t2", "hipertension_arterial",
                       "enfermedad_renal_cronica", "obesidad").
            section: Seccion del algoritmo ("all", "algoritmo", "metas",
                     "monitoreo", "medicamentos"). Default "all".

        Returns:
            Diccionario con el contenido de la seccion solicitada.
        """
        gpc = _GPC_DATABASE.get(condition)
        if gpc is None:
            disponibles = list(_GPC_DATABASE.keys())
            return {
                "error": f"Condicion '{condition}' no encontrada",
                "condiciones_disponibles": disponibles,
            }

        if section == "all":
            return gpc
        elif section == "algoritmo":
            return {"codigo": gpc["codigo"], "algoritmo": gpc.get("algoritmo", {})}
        elif section == "metas":
            return {"codigo": gpc["codigo"], "metas_terapeuticas": gpc.get("metas_terapeuticas", {})}
        elif section == "monitoreo":
            return {"codigo": gpc["codigo"], "monitoreo": gpc.get("monitoreo", {})}
        elif section == "medicamentos":
            return {
                "codigo": gpc["codigo"],
                "medicamentos_primera_linea": gpc.get("medicamentos_primera_linea", []),
            }
        else:
            return {"error": f"Seccion '{section}' no valida. Opciones: all, algoritmo, metas, monitoreo, medicamentos"}

    @mcp.tool()
    def get_referral_criteria(
        condition: str,
        urgency: str = "all",
    ) -> Dict[str, Any]:
        """
        Devuelve los criterios de referencia a segundo nivel para una condicion.

        Args:
            condition: Clave de la condicion clinica.
            urgency: "all" (todos), "programada" (1ro→2do), "urgente".

        Returns:
            Diccionario con los criterios de referencia.
        """
        gpc = _GPC_DATABASE.get(condition)
        if gpc is None:
            return {"error": f"Condicion '{condition}' no encontrada", "disponibles": list(_GPC_DATABASE.keys())}

        if urgency == "urgente":
            return {
                "codigo": gpc["codigo"],
                "tipo": "urgente",
                "criterios": gpc.get("criterios_referencia_urgente", []),
            }
        elif urgency == "programada":
            return {
                "codigo": gpc["codigo"],
                "tipo": "programada",
                "criterios": gpc.get("criterios_referencia_1_a_2", []),
            }
        else:
            return {
                "codigo": gpc["codigo"],
                "criterios_programada": gpc.get("criterios_referencia_1_a_2", []),
                "criterios_urgente": gpc.get("criterios_referencia_urgente", []),
            }

    @mcp.tool()
    def check_medication_compliance(
        condition: str,
        prescribed_medications: List[str],
    ) -> Dict[str, Any]:
        """
        Verifica si los medicamentos prescritos son coherentes con la GPC.

        Compara la lista de medicamentos prescritos con los de primera linea
        de la GPC correspondiente e identifica posibles omisiones.

        Args:
            condition: Clave de la condicion clinica.
            prescribed_medications: Lista de medicamentos prescritos
                (nombres genericos en minusculas).

        Returns:
            Diccionario con first_line_present, missing_first_line,
            compliance_score [0-1] y recomendaciones.
        """
        gpc = _GPC_DATABASE.get(condition)
        if gpc is None:
            return {"error": f"Condicion '{condition}' no encontrada"}

        first_line: List[str] = gpc.get("medicamentos_primera_linea", [])
        prescribed_lower = [m.lower() for m in prescribed_medications]

        present = []
        missing = []
        for med_entry in first_line:
            # Extraer solo el nombre generico (antes del primer espacio especial)
            generic = med_entry.split(" ")[0].lower()
            found = any(generic in p for p in prescribed_lower)
            (present if found else missing).append(med_entry)

        score = len(present) / len(first_line) if first_line else 1.0

        recomendaciones = []
        if missing:
            recomendaciones.append(
                f"Considerar agregar: {', '.join(m.split(' ')[0] for m in missing[:2])}"
            )
        if score >= 0.8:
            recomendaciones.append("Prescripcion coherente con GPC")

        return {
            "condicion": condition,
            "codigo_gpc": gpc["codigo"],
            "first_line_present": present,
            "missing_first_line": missing,
            "compliance_score": round(score, 2),
            "recomendaciones": recomendaciones,
        }

    @mcp.tool()
    def get_monitoring_schedule(
        condition: str,
        patient_context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Devuelve la frecuencia de seguimiento recomendada por la GPC.

        Args:
            condition: Clave de la condicion clinica.
            patient_context: Contexto opcional del paciente (grado DR, TFG, HbA1c).
                Permite personalizar la frecuencia segun severidad.

        Returns:
            Diccionario con el calendario de monitoreo y proximas citas.
        """
        gpc = _GPC_DATABASE.get(condition)
        if gpc is None:
            return {"error": f"Condicion '{condition}' no encontrada"}

        monitoreo = gpc.get("monitoreo", {})

        # Personalizar segun contexto del paciente
        notas_adicionales: List[str] = []
        if patient_context:
            # RD — ajustar frecuencia de fondo de ojo segun grado
            dr_grade = patient_context.get("dr_grade")
            if dr_grade is not None and condition == "retinopatia_diabetica":
                if dr_grade == 0:
                    notas_adicionales.append("Fondo de ojo: frecuencia ANUAL (grado 0)")
                elif dr_grade == 1:
                    notas_adicionales.append("Fondo de ojo: frecuencia cada 6 MESES (grado 1)")
                else:
                    notas_adicionales.append(
                        f"Fondo de ojo: REFERENCIA A OFTALMOLOGIA INMEDIATA (grado {dr_grade})"
                    )

            # ERC — ajustar segun TFG
            tfg = patient_context.get("egfr")
            if tfg is not None and condition == "enfermedad_renal_cronica":
                if tfg >= 60:
                    notas_adicionales.append("TFG >= 60: monitoreo anual")
                elif tfg >= 30:
                    notas_adicionales.append("TFG 30-59 (G3): monitoreo cada 3 meses")
                else:
                    notas_adicionales.append("TFG < 30 (G4-G5): monitoreo mensual + valoracion TRS")

        return {
            "condicion": condition,
            "codigo_gpc": gpc["codigo"],
            "calendario_monitoreo": monitoreo,
            "notas_personalizadas": notas_adicionales,
            "metas_terapeuticas": gpc.get("metas_terapeuticas", {}),
        }

else:
    # Stub cuando FastMCP no está instalado — permite importar el módulo
    class _GPCStub:
        """Stub de FastMCP para cuando la librería no está instalada."""

        def __getattr__(self, name):
            return lambda *a, **kw: {"error": "fastmcp no instalado — pip install fastmcp"}

    mcp = _GPCStub()  # type: ignore


# ─────────────────────────────────────────────────────────────────────────────
# API Python directa (sin MCP) — para llamadas internas del grafo LangGraph
# ─────────────────────────────────────────────────────────────────────────────

class GPCClient:
    """
    Cliente Python directo a la base de datos GPC (sin necesidad de servidor MCP).

    Util para llamadas internas desde clinical_graph.py cuando el servidor MCP
    no está levantado.

    Ejemplo:
        client = GPCClient()
        algo = client.get_algorithm("retinopatia_diabetica")
        criterios = client.get_referral_criteria("diabetes_mellitus_t2", urgency="urgente")
    """

    def get_algorithm(self, condition: str, section: str = "all") -> Dict[str, Any]:
        """Ver :func:`get_gpc_algorithm`."""
        gpc = _GPC_DATABASE.get(condition)
        if gpc is None:
            return {"error": f"Condicion '{condition}' no encontrada"}
        if section == "all":
            return gpc
        return gpc.get(section, {})

    def get_referral_criteria(
        self, condition: str, urgency: str = "all"
    ) -> Dict[str, Any]:
        """Ver :func:`get_referral_criteria`."""
        gpc = _GPC_DATABASE.get(condition)
        if gpc is None:
            return {"error": f"Condicion '{condition}' no encontrada"}
        if urgency == "urgente":
            return gpc.get("criterios_referencia_urgente", [])
        if urgency == "programada":
            return gpc.get("criterios_referencia_1_a_2", [])
        return {
            "programada": gpc.get("criterios_referencia_1_a_2", []),
            "urgente": gpc.get("criterios_referencia_urgente", []),
        }

    def check_medication(
        self, condition: str, medications: List[str]
    ) -> Dict[str, Any]:
        """Ver :func:`check_medication_compliance`."""
        if FastMCP is not None:
            # Reutilizar la implementacion del tool
            return check_medication_compliance(condition, medications)  # type: ignore[call-arg]
        gpc = _GPC_DATABASE.get(condition)
        if gpc is None:
            return {"error": f"Condicion '{condition}' no encontrada"}
        return {"medicamentos_primera_linea": gpc.get("medicamentos_primera_linea", [])}

    def list_conditions(self) -> List[str]:
        """Devuelve lista de condiciones disponibles."""
        return list(_GPC_DATABASE.keys())

    def get_cie10_codes(self, condition: str) -> List[str]:
        """Devuelve los codigos CIE-10 principales de la condicion."""
        gpc = _GPC_DATABASE.get(condition, {})
        return gpc.get("cie10_principales", [])


# ─────────────────────────────────────────────────────────────────────────────
# Punto de entrada standalone
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    if FastMCP is None:
        print("ERROR: fastmcp no instalado. Ejecutar: pip install fastmcp")
        raise SystemExit(1)
    mcp.run()
