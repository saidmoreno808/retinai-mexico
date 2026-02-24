"""
NOM-004-SSA3-2012 Compliance Validator.

Validates clinical notes against Mexican official standard for medical records.

Key requirements:
  - Patient identification (name, age, sex, CURP)
  - Date and time of consultation
  - Clinical history (interrogation, physical exam)
  - Diagnosis
  - Treatment plan
  - Physician signature and professional ID (cédula)
"""
from typing import Dict, List
from dataclasses import dataclass


@dataclass
class NOM004ValidationResult:
    """Result of NOM-004 compliance check."""
    
    is_compliant: bool
    missing_elements: List[str]
    warnings: List[str]
    score: float  # 0.0 to 1.0


class NOM004Validator:
    """Validates clinical notes against NOM-004-SSA3-2012."""
    
    REQUIRED_ELEMENTS = [
        "patient_name",
        "patient_age",
        "patient_sex",
        "consultation_date",
        "consultation_time",
        "clinical_history",
        "physical_exam",
        "diagnosis",
        "treatment_plan",
        "physician_signature",
        "physician_cedula",
    ]
    
    OPTIONAL_ELEMENTS = [
        "patient_curp",
        "allergies",
        "medications",
        "family_history",
    ]
    
    def validate(self, clinical_note: Dict) -> NOM004ValidationResult:
        """
        Validate a structured clinical note against NOM-004.
        
        Args:
            clinical_note: Dict with clinical note fields
            
        Returns:
            NOM004ValidationResult with compliance status
        """
        missing = []
        warnings = []
        
        # Check required elements
        for element in self.REQUIRED_ELEMENTS:
            if element not in clinical_note or not clinical_note[element]:
                missing.append(element)
        
        # Check optional but recommended elements
        for element in self.OPTIONAL_ELEMENTS:
            if element not in clinical_note or not clinical_note[element]:
                warnings.append(f"Missing recommended field: {element}")
        
        # Calculate compliance score
        present_required = len(self.REQUIRED_ELEMENTS) - len(missing)
        score = present_required / len(self.REQUIRED_ELEMENTS)
        
        is_compliant = len(missing) == 0
        
        return NOM004ValidationResult(
            is_compliant=is_compliant,
            missing_elements=missing,
            warnings=warnings,
            score=score,
        )
    
    def format_report(self, result: NOM004ValidationResult) -> str:
        """Generate human-readable compliance report."""
        
        status = "✅ CUMPLE" if result.is_compliant else "❌ NO CUMPLE"
        
        report = f"""
NOM-004-SSA3-2012 Compliance Report
{'='*50}

Status: {status}
Score: {result.score:.1%}

"""
        
        if result.missing_elements:
            report += "Elementos Faltantes:\n"
            for elem in result.missing_elements:
                report += f"  - {elem}\n"
            report += "\n"
        
        if result.warnings:
            report += "Advertencias:\n"
            for warn in result.warnings:
                report += f"  ⚠️  {warn}\n"
        
        return report


# Example usage
if __name__ == "__main__":
    validator = NOM004Validator()
    
    # Test with incomplete note
    sample_note = {
        "patient_name": "Juan Pérez",
        "patient_age": 45,
        "patient_sex": "M",
        "consultation_date": "2026-02-09",
        "diagnosis": "Retinopatía diabética moderada",
    }
    
    result = validator.validate(sample_note)
    print(validator.format_report(result))
