"""
Pydantic schemas — MetSyn Predictor v3
"""
from pydantic import BaseModel, Field
from typing   import List, Dict, Optional, Any


class PatientInput(BaseModel):
    """Input biomarkers for a single patient."""

    # ── Clinical biomarkers ──────────────────────────────────────────────────
    ldl_cholesterol:  float = Field(..., ge=50,  le=300, example=140.0,
        description="LDL Cholesterol (mg/dL). Normal < 100.")
    triglycerides:    float = Field(..., ge=50,  le=600, example=165.0,
        description="Triglycerides (mg/dL). MetSyn threshold >= 150.")
    hba1c:            float = Field(..., ge=4.0, le=12.0, example=6.1,
        description="HbA1c (%). Pre-diabetes 5.7-6.4, diabetes >= 6.5.")
    fasting_glucose:  float = Field(..., ge=60,  le=300, example=108.0,
        description="Fasting glucose (mg/dL). MetSyn threshold >= 100.")
    hdl_cholesterol:  float = Field(..., ge=20,  le=100, example=42.0,
        description="HDL Cholesterol (mg/dL). MetSyn threshold < 45.")
    bmi:              float = Field(..., ge=16,  le=50,  example=31.5,
        description="Body Mass Index. MetSyn threshold >= 30.")
    systolic_bp:      float = Field(..., ge=80,  le=200, example=134.0,
        description="Systolic blood pressure (mmHg). MetSyn threshold >= 130.")
    crp:              float = Field(..., ge=0,   le=20,  example=2.8,
        description="C-Reactive Protein (mg/L). Inflammation marker.")

    # ── miRNA biomarkers (fold-change vs healthy baseline) ───────────────────
    # le=6.0 to match UI max (research studies report up to ~5-6x fold change)
    # miR-33 is DOWNREGULATED in MetSyn — values below 0.9 indicate risk
    miR_122: float = Field(..., ge=0.1, le=6.0, example=1.45,
        description="miR-122 fold-change. Lipid metabolism & Fatty liver. UPREGULATED > 1.5 in MetSyn.")
    miR_33:  float = Field(..., ge=0.1, le=6.0, example=0.80,
        description="miR-33 fold-change. Cholesterol & HDL. DOWNREGULATED < 0.9 in MetSyn. (PMC8492848)")
    miR_21:  float = Field(..., ge=0.1, le=6.0, example=1.38,
        description="miR-21 fold-change. Chronic inflammation. UPREGULATED > 1.5 in MetSyn.")
    miR_103: float = Field(..., ge=0.1, le=6.0, example=1.71,
        description="miR-103 fold-change. Insulin resistance & Glucose. UPREGULATED > 1.4 in MetSyn.")
    miR_34a: float = Field(..., ge=0.1, le=6.0, example=1.80,
        description="miR-34a fold-change. Obesity metabolic stress. UPREGULATED > 1.5 in MetSyn. Strongest signal (log2FC=3.29).")

    model_config = {"json_schema_extra": {"example": {
        "ldl_cholesterol": 140.0, "triglycerides": 165.0,
        "hba1c": 6.1, "fasting_glucose": 108.0,
        "hdl_cholesterol": 42.0, "bmi": 31.5,
        "systolic_bp": 134.0, "crp": 2.8,
        "miR_122": 1.45, "miR_33": 0.80,
        "miR_21": 1.38, "miR_103": 1.71, "miR_34a": 1.80,
    }}}


# ── Per-model result ──────────────────────────────────────────────────────────
class TopFactor(BaseModel):
    feature    : str
    value      : float
    shap_value : float
    direction  : str

class ModelResult(BaseModel):
    prediction        : int
    label             : str
    probability       : float
    risk_level        : str
    confidence_pct    : float
    top_factors       : List[TopFactor]
    shap_values       : Dict[str, float]
    model_name        : str
    model_auc         : float
    mirna_importance  : float

# ── Full response (all three models) ─────────────────────────────────────────
class PredictionResponse(BaseModel):
    atp3_criteria     : Dict[str, bool]
    atp3_criteria_met : int
    clinical          : ModelResult
    mirna             : ModelResult
    ensemble          : ModelResult

# ── Batch ─────────────────────────────────────────────────────────────────────
class BatchInput(BaseModel):
    patients: List[PatientInput] = Field(..., max_length=100)

class BatchResponse(BaseModel):
    total   : int
    results : List[PredictionResponse]

# ── Backward-compatible aliases ───────────────────────────────────────────────
PredictionResponseV1 = PredictionResponse
