"""
Generador de recursos FHIR R4 para RetinAI México v2.

Fuente única de verdad para todos los recursos FHIR del sistema.
Importado por clinical_graph.py y clinical_audit_mcp.py.

Recursos soportados (FHIR R4):
  - Patient          — Identificación con CURP (OID México)
  - Encounter        — Consulta ambulatoria
  - Observation      — Grado DR, signos vitales (por separado)
  - DiagnosticReport — Reporte de imagen fondo de ojo
  - ServiceRequest   — Referencia a especialidad (oftalmología)
  - Bundle           — Colección completa del encuentro

Códigos estándar usados:
  - SNOMED CT: hallazgos oftalmológicos
  - LOINC: signos vitales
  - ICD-10 / CIE-10: diagnósticos (versión SSA México)
  - OID 2.16.840.1.113883.2.24.1: CURP México
"""
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional


# ─────────────────────────────────────────────
# CONSTANTES DE CODIFICACIÓN
# ─────────────────────────────────────────────

# Mapa grado ICDR → código SNOMED CT
_DR_SNOMED: Dict[int, Dict[str, str]] = {
    0: {"code": "371012006", "display": "Sin retinopatía diabética"},
    1: {"code": "312903003", "display": "Retinopatía diabética no proliferativa leve"},
    2: {"code": "312904009", "display": "Retinopatía diabética no proliferativa moderada"},
    3: {"code": "312905005", "display": "Retinopatía diabética no proliferativa severa"},
    4: {"code": "59276001",  "display": "Retinopatía diabética proliferativa"},
}

# Códigos LOINC para signos vitales
_LOINC_VITALS: Dict[str, Dict[str, str]] = {
    "ta_sistolica":  {"code": "8480-6",  "display": "Presión arterial sistólica",  "unit": "mmHg"},
    "ta_diastolica": {"code": "8462-4",  "display": "Presión arterial diastólica", "unit": "mmHg"},
    "fc":            {"code": "8867-4",  "display": "Frecuencia cardíaca",          "unit": "/min"},
    "fr":            {"code": "9279-1",  "display": "Frecuencia respiratoria",      "unit": "/min"},
    "temperatura":   {"code": "8310-5",  "display": "Temperatura corporal",         "unit": "Cel"},
    "spo2":          {"code": "2708-6",  "display": "Saturación de oxígeno",        "unit": "%"},
    "peso":          {"code": "29463-7", "display": "Peso corporal",                "unit": "kg"},
    "talla":         {"code": "8302-2",  "display": "Talla",                        "unit": "m"},
    "imc":           {"code": "39156-5", "display": "Índice de masa corporal",      "unit": "kg/m2"},
}

# Prioridad FHIR por nivel de triaje
_TRIAGE_PRIORITY: Dict[str, str] = {
    "verde":    "routine",
    "amarillo": "urgent",
    "rojo":     "stat",
}


def _now() -> str:
    return datetime.now().isoformat()


def _uid(prefix: str = "") -> str:
    """Genera un ID único con prefijo opcional."""
    return f"{prefix}{uuid.uuid4().hex[:12]}" if prefix else uuid.uuid4().hex[:12]


# ─────────────────────────────────────────────
# CLASE PRINCIPAL
# ─────────────────────────────────────────────

class FHIRGenerator:
    """Genera recursos FHIR R4 para el flujo clínico de RetinAI México.

    Ejemplo de uso básico:
        gen = FHIRGenerator()
        bundle = gen.build_complete_bundle(clinical_state)

    Ejemplo por recurso individual:
        patient  = gen.build_patient(patient_id, "GOMC800101HDFLNR09", "María González")
        obs      = gen.build_dr_observation(patient_id, dr_grade=2, confidence=0.92)
        bundle   = gen.build_bundle([patient, obs])
    """

    FHIR_VERSION = "R4"
    SYSTEM_CURP  = "urn:oid:2.16.840.1.113883.2.24.1"  # OID oficial CURP México

    # ── Patient ──────────────────────────────────────────────────────────────

    def build_patient(
        self,
        patient_id: str,
        curp: Optional[str],
        name: str,
        age: Optional[int] = None,
        sex: Optional[str] = None,   # "M" | "F"
        state_mx: Optional[str] = None,
        clinic_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Recurso Patient con CURP como identificador oficial.

        Args:
            patient_id: ID interno del sistema RetinAI.
            curp: CURP del paciente (18 caracteres). Puede ser None.
            name: Nombre completo.
            age: Edad en años (opcional).
            sex: "M" masculino, "F" femenino.
            state_mx: Estado de la República Mexicana.
            clinic_id: Identificador de la clínica de origen.

        Returns:
            Recurso Patient FHIR R4.
        """
        gender_map = {"M": "male", "F": "female"}
        resource: Dict[str, Any] = {
            "resourceType": "Patient",
            "id": patient_id,
            "meta": {
                "profile": ["http://hl7.org/fhir/StructureDefinition/Patient"],
                "tag": [{"system": "RetinAI", "code": "retinai-mx-v2"}],
            },
            "identifier": [
                {
                    "use": "official",
                    "system": self.SYSTEM_CURP,
                    "value": curp or "PENDIENTE",
                }
            ],
            "name": [{"use": "official", "text": name}],
        }

        if sex:
            resource["gender"] = gender_map.get(sex, "unknown")
        if age is not None:
            resource["extension"] = [
                {
                    "url": "http://retinai.mx/fhir/StructureDefinition/age",
                    "valueInteger": age,
                }
            ]
        if state_mx or clinic_id:
            resource["address"] = [
                {
                    "use": "home",
                    "state": state_mx or "",
                    "country": "MX",
                }
            ]
            if clinic_id:
                resource["managingOrganization"] = {"identifier": {"value": clinic_id}}

        return resource

    # ── Encounter ─────────────────────────────────────────────────────────────

    def build_encounter(
        self,
        patient_id: str,
        encounter_id: Optional[str] = None,
        encounter_type: str = "Tamizaje de retinopatía diabética",
        clinic_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Recurso Encounter para una consulta ambulatoria.

        Args:
            patient_id: ID del paciente (referencia Patient/{id}).
            encounter_id: ID del encuentro. Se genera automáticamente si es None.
            encounter_type: Tipo de consulta en texto libre.
            clinic_id: ID de la clínica / unidad médica.

        Returns:
            Recurso Encounter FHIR R4.
        """
        enc_id = encounter_id or f"enc-{patient_id}-{_uid()}"
        resource: Dict[str, Any] = {
            "resourceType": "Encounter",
            "id": enc_id,
            "status": "finished",
            "class": {
                "system": "http://terminology.hl7.org/CodeSystem/v3-ActCode",
                "code": "AMB",
                "display": "Ambulatorio",
            },
            "type": [
                {
                    "coding": [
                        {
                            "system": "http://snomed.info/sct",
                            "code": "11429006",
                            "display": "Consultation",
                        }
                    ],
                    "text": encounter_type,
                }
            ],
            "subject": {"reference": f"Patient/{patient_id}"},
            "period": {"start": _now()},
        }
        if clinic_id:
            resource["serviceProvider"] = {
                "identifier": {"value": clinic_id},
                "display": f"Unidad médica {clinic_id}",
            }
        return resource

    # ── Observation: Grado DR ─────────────────────────────────────────────────

    def build_dr_observation(
        self,
        patient_id: str,
        dr_grade: int,
        confidence: float = 0.0,
        triage_level: Optional[str] = None,
        findings: Optional[str] = None,
        encounter_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Observación del grado de retinopatía diabética (ICDR 0-4).

        Args:
            patient_id: ID del paciente.
            dr_grade: Grado ICDR (0=sin RD, 1=leve, 2=moderada, 3=severa, 4=proliferativa).
            confidence: Confianza del modelo (0.0-1.0).
            triage_level: Nivel de triaje ("verde"|"amarillo"|"rojo").
            findings: Texto con hallazgos clínicos.
            encounter_id: ID del encuentro asociado.

        Returns:
            Recurso Observation FHIR R4 con componentes DR Grade y confidence.
        """
        snomed = _DR_SNOMED.get(dr_grade, _DR_SNOMED[0])
        resource: Dict[str, Any] = {
            "resourceType": "Observation",
            "id": f"obs-dr-{patient_id}-{_uid()}",
            "status": "final",
            "category": [
                {
                    "coding": [
                        {
                            "system": "http://terminology.hl7.org/CodeSystem/observation-category",
                            "code": "imaging",
                            "display": "Imaging",
                        }
                    ]
                }
            ],
            "code": {
                "coding": [
                    {
                        "system": "http://snomed.info/sct",
                        "code": "312903003",
                        "display": "Diabetic retinopathy screening",
                    }
                ],
                "text": "Tamizaje de retinopatía diabética",
            },
            "subject": {"reference": f"Patient/{patient_id}"},
            "effectiveDateTime": _now(),
            "valueCodeableConcept": {
                "coding": [
                    {
                        "system": "http://snomed.info/sct",
                        "code": snomed["code"],
                        "display": snomed["display"],
                    }
                ],
                "text": snomed["display"],
            },
            "component": [
                {
                    "code": {"text": "DR Grade ICDR"},
                    "valueInteger": dr_grade,
                },
                {
                    "code": {"text": "Model Confidence"},
                    "valueQuantity": {
                        "value": round(confidence, 4),
                        "unit": "score",
                        "system": "http://unitsofmeasure.org",
                        "code": "1",
                    },
                },
            ],
            "device": {
                "display": "RetinAI México v2 — MedSigLIP + MedGemma 4B",
            },
        }

        if triage_level:
            resource["component"].append(
                {"code": {"text": "Triage Level"}, "valueString": triage_level}
            )
        if findings:
            resource["note"] = [{"text": findings}]
        if encounter_id:
            resource["encounter"] = {"reference": f"Encounter/{encounter_id}"}

        return resource

    # ── Observation: Signos Vitales ───────────────────────────────────────────

    def build_vital_signs_observations(
        self,
        patient_id: str,
        vital_signs: Dict[str, Any],
        encounter_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Genera una Observation FHIR por cada signo vital presente.

        Args:
            patient_id: ID del paciente.
            vital_signs: Dict con claves del modelo VitalSigns (ta_sistolica, fc, etc.).
            encounter_id: ID del encuentro asociado.

        Returns:
            Lista de recursos Observation FHIR R4 (uno por signo vital).
        """
        observations = []
        effective_dt = _now()

        for field, meta in _LOINC_VITALS.items():
            value = vital_signs.get(field)
            if value is None:
                continue
            obs: Dict[str, Any] = {
                "resourceType": "Observation",
                "id": f"obs-vs-{field}-{patient_id}-{_uid()}",
                "status": "final",
                "category": [
                    {
                        "coding": [
                            {
                                "system": "http://terminology.hl7.org/CodeSystem/observation-category",
                                "code": "vital-signs",
                                "display": "Vital Signs",
                            }
                        ]
                    }
                ],
                "code": {
                    "coding": [
                        {
                            "system": "http://loinc.org",
                            "code": meta["code"],
                            "display": meta["display"],
                        }
                    ],
                    "text": meta["display"],
                },
                "subject": {"reference": f"Patient/{patient_id}"},
                "effectiveDateTime": effective_dt,
                "valueQuantity": {
                    "value": float(value),
                    "unit": meta["unit"],
                    "system": "http://unitsofmeasure.org",
                    "code": meta["unit"],
                },
            }
            if encounter_id:
                obs["encounter"] = {"reference": f"Encounter/{encounter_id}"}
            observations.append(obs)

        return observations

    # ── DiagnosticReport ──────────────────────────────────────────────────────

    def build_diagnostic_report(
        self,
        patient_id: str,
        dr_grade: int,
        findings: Optional[str],
        observation_ids: Optional[List[str]] = None,
        encounter_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """DiagnosticReport que agrupa el análisis del fondo de ojo.

        Args:
            patient_id: ID del paciente.
            dr_grade: Grado ICDR (0-4).
            findings: Texto con hallazgos clínicos del análisis.
            observation_ids: IDs de Observations DR incluidas.
            encounter_id: ID del encuentro asociado.

        Returns:
            Recurso DiagnosticReport FHIR R4.
        """
        snomed = _DR_SNOMED.get(dr_grade, _DR_SNOMED[0])
        resource: Dict[str, Any] = {
            "resourceType": "DiagnosticReport",
            "id": f"dr-report-{patient_id}-{_uid()}",
            "status": "final",
            "category": [
                {
                    "coding": [
                        {
                            "system": "http://terminology.hl7.org/CodeSystem/v2-0074",
                            "code": "OPH",
                            "display": "Oftalmología",
                        }
                    ]
                }
            ],
            "code": {
                "coding": [
                    {
                        "system": "http://loinc.org",
                        "code": "24533-5",
                        "display": "Fundus imaging study",
                    }
                ],
                "text": "Análisis de fondo de ojo — RetinAI México",
            },
            "subject": {"reference": f"Patient/{patient_id}"},
            "effectiveDateTime": _now(),
            "issued": _now(),
            "conclusion": (
                f"Grado {dr_grade} — {snomed['display']}. "
                f"{findings or 'Sin hallazgos adicionales.'}"
            ),
            "conclusionCode": [
                {
                    "coding": [
                        {
                            "system": "http://snomed.info/sct",
                            "code": snomed["code"],
                            "display": snomed["display"],
                        }
                    ]
                }
            ],
        }

        if encounter_id:
            resource["encounter"] = {"reference": f"Encounter/{encounter_id}"}
        if observation_ids:
            resource["result"] = [
                {"reference": f"Observation/{obs_id}"}
                for obs_id in observation_ids
            ]

        return resource

    # ── ServiceRequest (referencia) ───────────────────────────────────────────

    def build_referral_service_request(
        self,
        patient_id: str,
        triage_level: str,
        diagnosis_cie10: Optional[str] = None,
        recommendation: Optional[str] = None,
        encounter_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """ServiceRequest de referencia a oftalmología / especialidad.

        Args:
            patient_id: ID del paciente.
            triage_level: "verde"|"amarillo"|"rojo" — determina la prioridad FHIR.
            diagnosis_cie10: Código y texto CIE-10 del diagnóstico.
            recommendation: Texto de la recomendación clínica.
            encounter_id: ID del encuentro de origen.

        Returns:
            Recurso ServiceRequest FHIR R4 con prioridad según triaje.
        """
        priority = _TRIAGE_PRIORITY.get(triage_level, "routine")
        resource: Dict[str, Any] = {
            "resourceType": "ServiceRequest",
            "id": f"ref-{patient_id}-{_uid()}",
            "status": "active",
            "intent": "order",
            "priority": priority,
            "code": {
                "coding": [
                    {
                        "system": "http://snomed.info/sct",
                        "code": "306206005",
                        "display": "Referral to ophthalmology service",
                    }
                ],
                "text": "Referencia a oftalmología",
            },
            "subject": {"reference": f"Patient/{patient_id}"},
            "authoredOn": _now(),
            "reasonCode": [
                {
                    "text": diagnosis_cie10 or "Retinopatía diabética identificada en tamizaje"
                }
            ],
            "note": [
                {"text": recommendation or f"Referencia urgente generada por RetinAI México (triaje {triage_level})."}
            ],
        }
        if encounter_id:
            resource["basedOn"] = [{"reference": f"Encounter/{encounter_id}"}]
        return resource

    # ── Bundle ────────────────────────────────────────────────────────────────

    def build_bundle(
        self,
        resources: List[Dict[str, Any]],
        bundle_id: Optional[str] = None,
        bundle_type: str = "collection",
    ) -> Dict[str, Any]:
        """Agrupa recursos FHIR en un Bundle.

        Args:
            resources: Lista de recursos FHIR (Patient, Observation, etc.).
            bundle_id: ID del bundle. Se genera automáticamente si es None.
            bundle_type: Tipo de bundle FHIR ("collection"|"transaction"|"document").

        Returns:
            Recurso Bundle FHIR R4.
        """
        return {
            "resourceType": "Bundle",
            "id": bundle_id or f"bundle-{_uid()}",
            "meta": {"lastUpdated": _now()},
            "type": bundle_type,
            "timestamp": _now(),
            "total": len(resources),
            "entry": [{"resource": r} for r in resources],
        }

    # ── Bundle completo desde ClinicalState ───────────────────────────────────

    def build_complete_bundle(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Construye el Bundle FHIR completo a partir de un ClinicalState.

        Es el punto de entrada principal usado por clinical_graph.generate_referral.
        Genera automáticamente todos los recursos relevantes según el estado clínico.

        Args:
            state: ClinicalState con los datos del paciente y resultados clínicos.

        Returns:
            Bundle FHIR R4 con Patient, Encounter, Observations, DiagnosticReport,
            y opcionalmente ServiceRequest si requires_referral=True.
        """
        patient_id = state.get("patient_id", f"pat-{_uid()}")
        encounter_id = f"enc-{patient_id}-{_uid()}"
        resources: List[Dict[str, Any]] = []

        # 1. Patient
        patient = self.build_patient(
            patient_id=patient_id,
            curp=state.get("curp"),
            name=state.get("patient_name", "Paciente"),
            age=state.get("age"),
            sex=state.get("sex"),
            state_mx=state.get("state"),
            clinic_id=state.get("clinic_id"),
        )
        resources.append(patient)

        # 2. Encounter
        encounter = self.build_encounter(
            patient_id=patient_id,
            encounter_id=encounter_id,
            clinic_id=state.get("clinic_id"),
        )
        resources.append(encounter)

        # 3. Signos vitales (uno por signo presente)
        vital_signs = state.get("vital_signs") or {}
        if vital_signs:
            vs_obs = self.build_vital_signs_observations(
                patient_id=patient_id,
                vital_signs=vital_signs,
                encounter_id=encounter_id,
            )
            resources.extend(vs_obs)

        # 4. Observation de grado DR (si hay resultado de imagen)
        dr_grade = state.get("dr_grade")
        dr_obs_id = None
        if dr_grade is not None:
            dr_obs = self.build_dr_observation(
                patient_id=patient_id,
                dr_grade=dr_grade,
                confidence=state.get("dr_confidence", 0.0),
                triage_level=state.get("triage_level"),
                findings=state.get("fundus_findings"),
                encounter_id=encounter_id,
            )
            resources.append(dr_obs)
            dr_obs_id = dr_obs["id"]

        # 5. DiagnosticReport del fondo de ojo
        if dr_grade is not None:
            report = self.build_diagnostic_report(
                patient_id=patient_id,
                dr_grade=dr_grade,
                findings=state.get("fundus_findings"),
                observation_ids=[dr_obs_id] if dr_obs_id else None,
                encounter_id=encounter_id,
            )
            resources.append(report)

        # 6. ServiceRequest de referencia (solo si requiere)
        if state.get("requires_referral"):
            referral = self.build_referral_service_request(
                patient_id=patient_id,
                triage_level=state.get("triage_level", "verde"),
                diagnosis_cie10=state.get("diagnosis_cie10"),
                recommendation=state.get("triage_recommendation"),
                encounter_id=encounter_id,
            )
            resources.append(referral)

        bundle_id = (
            f"bundle-{patient_id}-{datetime.now().strftime('%Y%m%d%H%M%S')}"
        )
        return self.build_bundle(resources, bundle_id=bundle_id)

    # ── Utilidad: serializar a JSON ───────────────────────────────────────────

    def to_json(self, resource: Dict[str, Any], indent: int = 2) -> str:
        """Serializa un recurso FHIR a JSON con indentación.

        Args:
            resource: Recurso FHIR (dict).
            indent: Nivel de indentación para el JSON resultante.

        Returns:
            String JSON del recurso.
        """
        import json
        return json.dumps(resource, ensure_ascii=False, indent=indent)

    def validate_bundle(self, bundle: Dict[str, Any]) -> Dict[str, Any]:
        """Validación básica de estructura del bundle (sin llamada a servidor FHIR).

        Comprueba campos obligatorios de FHIR R4 para cada resource type soportado.

        Args:
            bundle: Bundle FHIR a validar.

        Returns:
            Dict con claves "valid" (bool), "errors" (list), "warnings" (list).
        """
        errors: List[str] = []
        warnings: List[str] = []

        if bundle.get("resourceType") != "Bundle":
            errors.append("resourceType debe ser 'Bundle'")
        if "type" not in bundle:
            errors.append("Bundle sin campo 'type'")
        if "entry" not in bundle or not bundle["entry"]:
            warnings.append("Bundle sin entries")
            return {"valid": not errors, "errors": errors, "warnings": warnings}

        required_by_type: Dict[str, List[str]] = {
            "Patient":         ["id", "identifier", "name"],
            "Encounter":       ["id", "status", "class", "subject"],
            "Observation":     ["id", "status", "code", "subject"],
            "DiagnosticReport":["id", "status", "code", "subject"],
            "ServiceRequest":  ["id", "status", "intent", "code", "subject"],
        }

        for i, entry in enumerate(bundle.get("entry", [])):
            resource = entry.get("resource", {})
            rt = resource.get("resourceType", "Unknown")
            required = required_by_type.get(rt, [])
            for field in required:
                if field not in resource:
                    errors.append(f"Entry {i} ({rt}): falta campo obligatorio '{field}'")

        return {
            "valid": len(errors) == 0,
            "errors": errors,
            "warnings": warnings,
            "total_resources": len(bundle.get("entry", [])),
        }


# ─────────────────────────────────────────────
# INSTANCIA GLOBAL (singleton para importación directa)
# ─────────────────────────────────────────────

_generator = FHIRGenerator()

# Funciones de conveniencia para imports directos
build_patient = _generator.build_patient
build_encounter = _generator.build_encounter
build_dr_observation = _generator.build_dr_observation
build_vital_signs_observations = _generator.build_vital_signs_observations
build_diagnostic_report = _generator.build_diagnostic_report
build_referral_service_request = _generator.build_referral_service_request
build_bundle = _generator.build_bundle
build_complete_bundle = _generator.build_complete_bundle


# ─────────────────────────────────────────────
# DEMO / TEST RÁPIDO
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import json

    gen = FHIRGenerator()

    # Estado clínico de prueba
    state = {
        "patient_id":        "PAT-001",
        "curp":              "GOMC800101HDFLNR09",
        "patient_name":      "María González Castillo",
        "age":               45,
        "sex":               "F",
        "state":             "Oaxaca",
        "clinic_id":         "IMSS-UMF-001",
        "dr_grade":          2,
        "dr_confidence":     0.87,
        "triage_level":      "amarillo",
        "fundus_findings":   "Microaneurismas y exudados duros en área macular.",
        "diagnosis_cie10":   "H36.0 Retinopatía diabética moderada",
        "requires_referral": True,
        "triage_recommendation": "Referencia programada a oftalmología en 30 días.",
        "vital_signs": {
            "ta_sistolica": 145,
            "ta_diastolica": 92,
            "fc": 78,
            "peso": 72.5,
            "talla": 1.58,
            "imc": 29.1,
        },
    }

    bundle = gen.build_complete_bundle(state)
    validation = gen.validate_bundle(bundle)

    print(f"Bundle generado: {bundle['total']} recursos")
    print(f"Validacion: {'VALIDO' if validation['valid'] else 'INVALIDO'}")
    if validation["errors"]:
        for e in validation["errors"]:
            print(f"  ERROR: {e}")
    if validation["warnings"]:
        for w in validation["warnings"]:
            print(f"  WARN: {w}")

    for entry in bundle["entry"]:
        rt = entry["resource"]["resourceType"]
        rid = entry["resource"].get("id", "?")
        print(f"  - {rt}: {rid}")

    print("\nJSON (primeros 500 chars):")
    print(json.dumps(bundle, ensure_ascii=False, indent=2)[:500])
