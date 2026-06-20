"""
Config — paths and feature lists for three-model MetSyn API
"""
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_CLINICAL_PATH  = os.path.join(BASE_DIR, "model_clinical.pkl")
SCALER_CLINICAL_PATH = os.path.join(BASE_DIR, "scaler_clinical.pkl")
MODEL_MIRNA_PATH     = os.path.join(BASE_DIR, "model_mirna.pkl")
SCALER_MIRNA_PATH    = os.path.join(BASE_DIR, "scaler_mirna.pkl")
METADATA_PATH        = os.path.join(BASE_DIR, "models_metadata.json")

FEATURES_CLINICAL = [
    "ldl_cholesterol", "triglycerides", "hba1c", "fasting_glucose",
    "hdl_cholesterol", "bmi", "systolic_bp", "crp",
    "metabolic_risk_score", "cardiovascular_risk_score",
    "health_score", "nutrient_score",
    "biomarkers_out_of_range", "biomarker_abnormal_rate",
]

FEATURES_MIRNA = FEATURES_CLINICAL + [
    "miR_122", "miR_33", "miR_21", "miR_103", "miR_34a",
    "mir_composite_score",
]

# Keep backward-compatible FEATURES alias
FEATURES = FEATURES_MIRNA
