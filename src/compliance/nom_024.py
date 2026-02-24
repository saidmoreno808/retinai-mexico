"""
NOM-024-SSA3-2012 — Sistema de Información de Registro Electrónico para la Salud (SIRES).

Implementa los criterios de interoperabilidad del Expediente Clínico Electrónico (ECE)
según la NOM-024-SSA3-2012 (DOF 30-nov-2012):

  - Catálogos de datos estándar (SNOMED-CT mexicano, CIE-10, LOINC)
  - Validación de estructura del ECE según Anexo A de la norma
  - Interoperabilidad con FHIR R4 y HL7 v2.x
  - Metadatos mínimos del documento clínico electrónico
  - Firma electrónica y sellado de tiempo (referencia)
  - Compatibilidad con plataformas IMSS Digital / ISSSTE Digital / SSA eClínicas

La NOM-024 complementa la NOM-004 (qué debe contener el ECE) definiendo
CÓMO intercambiarse entre sistemas de información en salud.

Referencia normativa:
  DOF 30-11-2012 — NOM-024-SSA3-2012
  DOF 05-10-2022 — Modificación NOM-024
  ISO/TR 20514:2005 — Electronic Health Record Definition
  HL7 v2.6 — Messaging Standard
  FHIR R4 (HL7) — Fast Healthcare Interoperability Resources
"""
from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple


# ─────────────────────────────────────────────────────────────────────────────
# Catálogos NOM-024 (Anexo B — Catálogos de Referencia)
# ─────────────────────────────────────────────────────────────────────────────

# Catálogo de tipos de documento clínico (NOM-024 Anexo A, Tabla 1)
_DOCUMENT_TYPES: Dict[str, str] = {
    "CONS":  "Nota de consulta externa",
    "HOSP":  "Nota de ingreso hospitalario",
    "PROG":  "Nota de evolución / progreso",
    "ALTA":  "Nota de egreso / alta hospitalaria",
    "CIRUG": "Nota preoperatoria",
    "POSOP": "Nota postoperatoria",
    "REFER": "Nota de referencia/traslado",
    "INTER": "Nota de interconsulta",
    "EMERG": "Nota de urgencias",
    "ENFER": "Nota de enfermería",
    "RADIO": "Informe radiológico",
    "LAB":   "Resultado de laboratorio",
    "RECETA":"Receta médica",
    "CONSEN":"Consentimiento informado",
}

# Unidades de medida LOINC/UCUM para signos vitales (NOM-024 Tabla 4)
_VITAL_UNITS: Dict[str, str] = {
    "systolic_bp":        "mm[Hg]",
    "diastolic_bp":       "mm[Hg]",
    "heart_rate":         "/min",
    "respiratory_rate":   "/min",
    "temperature":        "Cel",
    "oxygen_saturation":  "%",
    "weight":             "kg",
    "height":             "cm",
    "bmi":                "kg/m2",
    "glucose":            "mg/dL",
    "hba1c":              "%",
}

# Códigos LOINC para signos vitales (NOM-024 Tabla 4 — vinculación)
_VITAL_LOINC: Dict[str, str] = {
    "systolic_bp":        "8480-6",
    "diastolic_bp":       "8462-4",
    "heart_rate":         "8867-4",
    "respiratory_rate":   "9279-1",
    "temperature":        "8310-5",
    "oxygen_saturation":  "2708-6",
    "weight":             "29463-7",
    "height":             "8302-2",
    "bmi":                "39156-5",
    "glucose_fasting":    "1558-6",
    "hba1c":              "4548-4",
}

# Niveles de confidencialidad (NOM-024 Anexo A, Tabla 2)
_CONFIDENTIALITY_LEVELS: Dict[str, str] = {
    "N":    "Normal — acceso por personal autorizado",
    "R":    "Restringido — acceso por especialista tratante",
    "V":    "Very restricted — acceso solo por médico responsable",
    "U":    "Unrestricted — datos anonimizados para investigación",
}

# Sistemas de codificación soportados (NOM-024 Art. 5.1.3)
_CODING_SYSTEMS: Dict[str, str] = {
    "CIE-10":   "http://hl7.org/fhir/sid/icd-10",
    "LOINC":    "http://loinc.org",
    "SNOMED":   "http://snomed.info/sct",
    "UCUM":     "http://unitsofmeasure.org",
    "NOM-004":  "urn:oid:2.16.840.1.113883.6.96.MX",
    "CURP":     "urn:oid:2.16.840.1.113883.6.96.MX.CURP",
}

# Establecimientos de salud (claves CLUES — Clave Única de Establecimientos)
# Solo para validación de formato: SSBBMMNNNNNN (12 chars alfanuméricos)
_CLUES_PATTERN = re.compile(r'^[A-Z]{2}\d{2}[A-Z]{2}\d{6}$')

# Formato de cédula profesional: 7-8 dígitos
_CEDULA_PATTERN = re.compile(r'^\d{7,8}$')

# CURP: 18 caracteres con patrón específico
_CURP_PATTERN = re.compile(
    r'^[A-Z]{4}\d{6}[HM][A-Z]{2}[B-DF-HJ-NP-TV-Z]{3}[A-Z0-9]\d$'
)


# ─────────────────────────────────────────────────────────────────────────────
# Dataclasses
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ECEMetadata:
    """
    Metadatos mínimos del Documento Clínico Electrónico (NOM-024 Art. 5.1).

    Estos metadatos deben acompañar a todo ECE para garantizar
    su trazabilidad, autenticidad e interoperabilidad.
    """

    document_id: str                          # UUID único del documento
    document_type: str                        # Clave del tipo (ver _DOCUMENT_TYPES)
    patient_curp: str                         # CURP del paciente (identificador nacional)
    patient_id_local: str                     # ID en el sistema local
    author_cedula: str                        # Cédula profesional del autor
    author_name: str                          # Nombre completo del autor
    institution_clues: str                    # Clave CLUES del establecimiento
    institution_name: str                     # Nombre del establecimiento
    creation_datetime: str                    # ISO 8601
    confidentiality: str = "N"                # Nivel de confidencialidad
    language: str = "es-MX"                   # Idioma (BCP-47)
    version: str = "1.0"                      # Versión del documento
    parent_document_id: Optional[str] = None  # Si es addendum/corrección
    digital_signature: Optional[str] = None   # Hash de firma electrónica
    status: str = "final"                     # "draft" | "final" | "corrected"


@dataclass
class NOM024ValidationResult:
    """Resultado de validación de un ECE contra NOM-024."""

    is_compliant: bool
    score: float                        # [0.0, 1.0]
    metadata_valid: bool
    coding_valid: bool
    structure_valid: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    recommendations: List[str] = field(default_factory=list)


@dataclass
class InteroperabilityReport:
    """Reporte de interoperabilidad con otros sistemas de salud."""

    hl7_compatible: bool
    fhir_r4_compatible: bool
    clues_valid: bool
    loinc_coded_vitals: int             # Número de vitales con código LOINC
    cie10_coded_diagnoses: int          # Diagnósticos con CIE-10
    missing_loinc: List[str]            # Vitales sin LOINC
    missing_coding: List[str]           # Campos sin codificación estándar


# ─────────────────────────────────────────────────────────────────────────────
# Validador NOM-024
# ─────────────────────────────────────────────────────────────────────────────

class NOM024Validator:
    """
    Validador de cumplimiento con NOM-024-SSA3-2012.

    Verifica que los documentos clínicos electrónicos cumplan con
    los criterios de interoperabilidad, codificación y estructura
    definidos por la norma.

    Complementa NOM004Validator (que valida el CONTENIDO del expediente)
    al validar la FORMA y ESTRUCTURA del documento electrónico.
    """

    # Campos de metadatos obligatorios (NOM-024 Art. 5.1.1)
    _REQUIRED_METADATA = [
        "document_id", "document_type", "patient_curp", "author_cedula",
        "institution_clues", "creation_datetime",
    ]

    # Secciones mínimas del ECE (NOM-024 Art. 5.2)
    _REQUIRED_SECTIONS = [
        "patient_demographics",  # Datos demográficos
        "clinical_content",      # Contenido clínico (nota, resultados)
        "author_info",           # Información del autor
        "institution_info",      # Información del establecimiento
    ]

    def validate_metadata(self, metadata: ECEMetadata) -> Tuple[bool, List[str]]:
        """
        Valida los metadatos del ECE según NOM-024 Art. 5.1.

        Args:
            metadata: Objeto ECEMetadata a validar.

        Returns:
            (válido, lista_de_errores)
        """
        errors: List[str] = []

        # Validar document_id (debe ser UUID)
        try:
            uuid.UUID(metadata.document_id)
        except ValueError:
            errors.append(f"document_id inválido: '{metadata.document_id}' no es UUID")

        # Validar tipo de documento
        if metadata.document_type not in _DOCUMENT_TYPES:
            errors.append(
                f"document_type inválido: '{metadata.document_type}'. "
                f"Válidos: {list(_DOCUMENT_TYPES.keys())}"
            )

        # Validar CURP
        if metadata.patient_curp and not _CURP_PATTERN.match(metadata.patient_curp):
            errors.append(f"CURP inválido: '{metadata.patient_curp}'")

        # Validar cédula profesional
        if metadata.author_cedula and not _CEDULA_PATTERN.match(metadata.author_cedula):
            errors.append(
                f"Cédula profesional inválida: '{metadata.author_cedula}' "
                f"(debe ser 7-8 dígitos)"
            )

        # Validar CLUES
        if metadata.institution_clues and not _CLUES_PATTERN.match(metadata.institution_clues):
            errors.append(
                f"CLUES inválida: '{metadata.institution_clues}' "
                f"(formato esperado: SSBBMMNNNNNN)"
            )

        # Validar nivel de confidencialidad
        if metadata.confidentiality not in _CONFIDENTIALITY_LEVELS:
            errors.append(
                f"Nivel de confidencialidad inválido: '{metadata.confidentiality}'. "
                f"Válidos: {list(_CONFIDENTIALITY_LEVELS.keys())}"
            )

        # Validar datetime ISO 8601
        try:
            datetime.fromisoformat(metadata.creation_datetime.replace("Z", "+00:00"))
        except ValueError:
            errors.append(
                f"creation_datetime no es ISO 8601: '{metadata.creation_datetime}'"
            )

        return len(errors) == 0, errors

    def validate_vital_signs(
        self, vital_signs: Dict[str, Any]
    ) -> Tuple[bool, List[str], List[str]]:
        """
        Valida que los signos vitales tengan códigos LOINC y unidades UCUM.

        NOM-024 Art. 5.3: Todos los datos cuantificables deben expresarse
        con código LOINC y unidad UCUM cuando exista codificación estándar.

        Args:
            vital_signs: Diccionario {campo: valor}.

        Returns:
            (todos_codificados, errores, advertencias)
        """
        errors: List[str] = []
        warnings: List[str] = []

        for field_name, value in vital_signs.items():
            if value is None:
                continue
            if field_name not in _VITAL_LOINC:
                warnings.append(
                    f"Campo '{field_name}' sin código LOINC — "
                    f"verificar si corresponde a un código estándar"
                )
            else:
                # Verificar rango clínico básico
                if field_name == "oxygen_saturation" and value < 50:
                    errors.append(
                        f"SpO2 = {value}% fuera de rango fisiológico (< 50%)"
                    )
                elif field_name == "systolic_bp" and not (50 <= value <= 300):
                    warnings.append(
                        f"TA sistólica = {value} mmHg fuera de rango habitual (50-300)"
                    )
                elif field_name == "heart_rate" and not (20 <= value <= 300):
                    warnings.append(
                        f"FC = {value} lat/min fuera de rango habitual (20-300)"
                    )

        return len(errors) == 0, errors, warnings

    def validate_ece_structure(
        self, ece_document: Dict[str, Any]
    ) -> NOM024ValidationResult:
        """
        Validación completa de un ECE contra NOM-024.

        Verifica: metadatos, codificación, estructura y signos vitales.

        Args:
            ece_document: Diccionario que representa el ECE completo.

        Returns:
            NOM024ValidationResult con score y hallazgos.
        """
        errors: List[str] = []
        warnings: List[str] = []
        recommendations: List[str] = []

        # 1. Validar secciones mínimas
        structure_valid = True
        for section in self._REQUIRED_SECTIONS:
            if section not in ece_document:
                errors.append(f"Sección requerida ausente: '{section}'")
                structure_valid = False

        # 2. Validar metadatos si existen
        metadata_valid = True
        if "metadata" in ece_document:
            meta = ece_document["metadata"]
            if isinstance(meta, dict):
                # Verificar campos mínimos
                for req_field in self._REQUIRED_METADATA:
                    if req_field not in meta or not meta[req_field]:
                        errors.append(f"Metadato requerido ausente: '{req_field}'")
                        metadata_valid = False

                # Validar CURP si presente
                curp = meta.get("patient_curp", "")
                if curp and not _CURP_PATTERN.match(curp):
                    errors.append(f"CURP en metadatos inválido: '{curp}'")
                    metadata_valid = False
        else:
            warnings.append("Sección 'metadata' ausente — recomendada por NOM-024 Art. 5.1")
            recommendations.append("Agregar metadatos del documento (document_id, CLUES, autor)")

        # 3. Validar codificación
        coding_valid = True
        clinical = ece_document.get("clinical_content", {})
        if isinstance(clinical, dict):
            # Verificar que diagnósticos tengan CIE-10
            diagnoses = clinical.get("diagnoses", [])
            for i, dx in enumerate(diagnoses):
                if isinstance(dx, dict) and "code" not in dx:
                    warnings.append(f"Diagnóstico {i+1} sin código CIE-10")
                    coding_valid = False

            # Verificar signos vitales con LOINC
            vitals = clinical.get("vital_signs", {})
            if vitals:
                _, vital_errors, vital_warnings = self.validate_vital_signs(vitals)
                errors.extend(vital_errors)
                warnings.extend(vital_warnings)
                if vital_errors:
                    coding_valid = False

        # 4. Calcular score
        checks = [structure_valid, metadata_valid, coding_valid]
        score = sum(checks) / len(checks)

        # Ajustar por errores críticos
        if errors:
            score = max(0.0, score - 0.1 * len(errors))

        is_compliant = score >= 0.80 and not errors

        if not is_compliant:
            recommendations.append(
                "Revisar NOM-024-SSA3-2012 Anexo A para estructura mínima del ECE"
            )

        return NOM024ValidationResult(
            is_compliant=is_compliant,
            score=round(score, 2),
            metadata_valid=metadata_valid,
            coding_valid=coding_valid,
            structure_valid=structure_valid,
            errors=errors,
            warnings=warnings,
            recommendations=recommendations,
        )

    def check_interoperability(
        self, clinical_state: Dict[str, Any]
    ) -> InteroperabilityReport:
        """
        Verifica la interoperabilidad del estado clínico con estándares externos.

        Evalúa compatibilidad HL7, FHIR R4, CLUES y porcentaje de codificación.

        Args:
            clinical_state: Estado clínico de LangGraph (ClinicalState).

        Returns:
            InteroperabilityReport con hallazgos de interoperabilidad.
        """
        # Verificar compatibilidad FHIR R4
        # Un estado es FHIR-compatible si tiene patient_id, diagnosis con CIE-10,
        # y puede construirse un Bundle válido
        has_patient_id = bool(clinical_state.get("patient_id"))
        has_curp = bool(clinical_state.get("curp"))
        has_diagnosis = bool(clinical_state.get("diagnosis_cie10"))
        fhir_compatible = has_patient_id and has_diagnosis

        # Verificar compatibilidad HL7 v2
        # HL7 requiere MSH segment — aproximado por presencia de metadatos básicos
        hl7_compatible = has_patient_id and has_curp

        # CLUES del establecimiento
        clinic_id = clinical_state.get("clinic_id", "")
        clues_valid = bool(clinic_id and _CLUES_PATTERN.match(str(clinic_id)))

        # Signos vitales con LOINC
        vitals = clinical_state.get("vital_signs", {})
        loinc_coded = [v for v in vitals.keys() if v in _VITAL_LOINC] if vitals else []
        missing_loinc = [v for v in vitals.keys() if v not in _VITAL_LOINC] if vitals else []

        # Diagnósticos con CIE-10
        cie10_count = 0
        missing_coding: List[str] = []
        if clinical_state.get("diagnosis_cie10"):
            cie10_count = 1
        else:
            missing_coding.append("diagnosis_cie10")

        if not clinical_state.get("dr_grade") and clinical_state.get("dr_grade") != 0:
            missing_coding.append("dr_grade_cie10")

        return InteroperabilityReport(
            hl7_compatible=hl7_compatible,
            fhir_r4_compatible=fhir_compatible,
            clues_valid=clues_valid,
            loinc_coded_vitals=len(loinc_coded),
            cie10_coded_diagnoses=cie10_count,
            missing_loinc=missing_loinc,
            missing_coding=missing_coding,
        )

    # ─────────────────────────────────────────────────────────────────────
    # UTILIDADES
    # ─────────────────────────────────────────────────────────────────────

    @staticmethod
    def get_loinc_code(vital_field: str) -> Optional[str]:
        """Retorna el código LOINC para un campo de signo vital."""
        return _VITAL_LOINC.get(vital_field)

    @staticmethod
    def get_ucum_unit(vital_field: str) -> Optional[str]:
        """Retorna la unidad UCUM para un campo de signo vital."""
        return _VITAL_UNITS.get(vital_field)

    @staticmethod
    def list_document_types() -> Dict[str, str]:
        """Retorna el catálogo de tipos de documento NOM-024."""
        return dict(_DOCUMENT_TYPES)

    @staticmethod
    def list_coding_systems() -> Dict[str, str]:
        """Retorna los sistemas de codificación soportados."""
        return dict(_CODING_SYSTEMS)

    @staticmethod
    def validate_clues(clues: str) -> bool:
        """Valida formato de Clave Única de Establecimientos de Salud."""
        return bool(_CLUES_PATTERN.match(clues.upper()))

    @staticmethod
    def validate_curp(curp: str) -> bool:
        """Valida CURP mexicano con patrón completo."""
        return bool(_CURP_PATTERN.match(curp.upper()))

    def generate_ece_metadata(
        self,
        patient_curp: str,
        patient_id: str,
        author_cedula: str,
        author_name: str,
        institution_clues: str,
        institution_name: str,
        document_type: str = "CONS",
    ) -> ECEMetadata:
        """
        Genera metadatos mínimos para un nuevo ECE.

        Asigna UUID automático y timestamp actual.

        Args:
            patient_curp: CURP del paciente.
            patient_id: ID local del paciente.
            author_cedula: Cédula profesional del médico.
            author_name: Nombre completo del médico.
            institution_clues: Clave CLUES del establecimiento.
            institution_name: Nombre del establecimiento.
            document_type: Tipo de documento (default "CONS" = consulta).

        Returns:
            ECEMetadata listo para adjuntar al documento.
        """
        return ECEMetadata(
            document_id=str(uuid.uuid4()),
            document_type=document_type,
            patient_curp=patient_curp.upper(),
            patient_id_local=patient_id,
            author_cedula=author_cedula,
            author_name=author_name,
            institution_clues=institution_clues.upper(),
            institution_name=institution_name,
            creation_datetime=datetime.utcnow().isoformat() + "Z",
        )

    def to_fhir_composition_stub(self, metadata: ECEMetadata) -> Dict[str, Any]:
        """
        Genera un stub de FHIR Composition Resource a partir de metadatos ECE.

        El Composition es el recurso FHIR que encapsula un documento clínico
        y vincula sus secciones (equivalente al ECE en NOM-024).

        Args:
            metadata: Metadatos del ECE.

        Returns:
            Diccionario FHIR Composition (parcial — secciones se agregan externamente).
        """
        return {
            "resourceType": "Composition",
            "id": metadata.document_id,
            "status": metadata.status,
            "type": {
                "coding": [{
                    "system": "http://loinc.org",
                    "code": "34133-9",  # LOINC para nota de consulta externa
                    "display": _DOCUMENT_TYPES.get(metadata.document_type, metadata.document_type),
                }]
            },
            "subject": {
                "identifier": {
                    "system": _CODING_SYSTEMS["CURP"],
                    "value": metadata.patient_curp,
                }
            },
            "date": metadata.creation_datetime,
            "author": [{
                "display": metadata.author_name,
                "identifier": {
                    "system": "urn:oid:2.16.840.1.113883.6.96.MX.CEDULA",
                    "value": metadata.author_cedula,
                },
            }],
            "title": _DOCUMENT_TYPES.get(metadata.document_type, "Documento Clínico"),
            "confidentiality": metadata.confidentiality,
            "custodian": {
                "display": metadata.institution_name,
                "identifier": {
                    "system": "urn:oid:2.16.840.1.113883.6.96.MX.CLUES",
                    "value": metadata.institution_clues,
                },
            },
            "language": metadata.language,
            "meta": {
                "profile": ["http://hl7.org/fhir/StructureDefinition/clinicaldocument"],
                "tag": [{
                    "system": "urn:oid:2.16.840.1.113883.6.96.MX.NOM024",
                    "code": "NOM-024-SSA3-2012",
                    "display": "Expediente Clínico Electrónico — México",
                }],
            },
        }
