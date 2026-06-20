"""
=============================================================
METABOLIC SYNDROME PREDICTION — PHASE 3: FastAPI BACKEND v3
Three-model API: Clinical RF | miRNA XGBoost | Ensemble
=============================================================
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
import joblib, json, shap
import numpy as np
import pandas as pd
from app.schemas import PatientInput, PredictionResponse, BatchInput, BatchResponse
from app.config  import (FEATURES_CLINICAL, FEATURES_MIRNA,
                          MODEL_CLINICAL_PATH, SCALER_CLINICAL_PATH,
                          MODEL_MIRNA_PATH, SCALER_MIRNA_PATH,
                          METADATA_PATH)

ml = {}   # holds all loaded artifacts

@asynccontextmanager
async def lifespan(app: FastAPI):
    print("[startup] Loading all three models...")
    ml["model_clinical"]    = joblib.load(MODEL_CLINICAL_PATH)
    ml["scaler_clinical"]   = joblib.load(SCALER_CLINICAL_PATH)
    ml["model_mirna"]       = joblib.load(MODEL_MIRNA_PATH)
    ml["scaler_mirna"]      = joblib.load(SCALER_MIRNA_PATH)
    ml["explainer_clinical"]= shap.TreeExplainer(ml["model_clinical"])
    ml["explainer_mirna"]   = shap.TreeExplainer(ml["model_mirna"])
    with open(METADATA_PATH) as f:
        ml["metadata"] = json.load(f)
    print("[startup] ✓ Clinical RF  loaded")
    print("[startup] ✓ miRNA XGBoost loaded")
    print("[startup] ✓ Ensemble ready")
    yield
    ml.clear()

app = FastAPI(
    title       = "MetSyn Predictor API — Three-Model",
    description = "Clinical | miRNA-Aware | Ensemble prediction modes.",
    version     = "3.0.0",
    lifespan    = lifespan,
)
import os

allowed_origins = os.environ.get("ALLOWED_ORIGINS", "*")
origins_list = ["*"] if allowed_origins == "*" else [o.strip() for o in allowed_origins.split(",")]

app.add_middleware(
    CORSMiddleware, allow_origins=origins_list,
    allow_credentials=True, allow_methods=["*"], allow_headers=["*"],
)


# ── Input builder ─────────────────────────────────────────────────────────────
def _build_row(patient: PatientInput) -> dict:
    """Build full feature dict with auto-computed score + miRNA composite."""
    p = patient
    clinical_avg = min(100, max(0,
        (p.ldl_cholesterol - 50) / 250 * 100 * 0.3 +
        (p.bmi - 16)             / 34  * 100 * 0.3 +
        (p.hba1c - 4.0)          / 8   * 100 * 0.2 +
        (100 - p.hdl_cholesterol)/ 80  * 100 * 0.2
    ))
    ab = sum([p.ldl_cholesterol>130, p.triglycerides>150, p.hba1c>5.7,
              p.fasting_glucose>100, p.hdl_cholesterol<45, p.bmi>30,
              p.systolic_bp>130,     p.crp>3.0])
    mir_comp = round(
        (1.0 if p.miR_122>1.5 else 0.0)*0.25 +
        (1.0 if p.miR_33 <0.9 else 0.0)*0.25 +   # DOWN = risk
        (1.0 if p.miR_21 >1.5 else 0.0)*0.20 +
        (1.0 if p.miR_103>1.4 else 0.0)*0.15 +
        (1.0 if p.miR_34a>1.5 else 0.0)*0.15, 3)
    return {
        "ldl_cholesterol":p.ldl_cholesterol,"triglycerides":p.triglycerides,
        "hba1c":p.hba1c,"fasting_glucose":p.fasting_glucose,
        "hdl_cholesterol":p.hdl_cholesterol,"bmi":p.bmi,
        "systolic_bp":p.systolic_bp,"crp":p.crp,
        "metabolic_risk_score":     round(clinical_avg,1),
        "cardiovascular_risk_score":round(clinical_avg*0.85,1),
        "health_score":             round(max(0,100-clinical_avg*0.8),1),
        "nutrient_score":           round(max(0,100-clinical_avg*0.6),1),
        "biomarkers_out_of_range":  float(ab),
        "biomarker_abnormal_rate":  round(ab/8,3),
        "miR_122":p.miR_122,"miR_33":p.miR_33,"miR_21":p.miR_21,
        "miR_103":p.miR_103,"miR_34a":p.miR_34a,
        "mir_composite_score":mir_comp,
    }


def _shap_top5(sv_raw, features, row_df):
    if isinstance(sv_raw, list):
        sv = [float(v) for v in sv_raw[1][0]]
    elif sv_raw.ndim == 3:
        sv = [float(v) for v in sv_raw[0,:,1]]
    else:
        sv = [float(v) for v in sv_raw[0]]
    top = sorted(range(len(sv)), key=lambda i: abs(sv[i]), reverse=True)[:5]
    return (
        sv,
        [{"feature":features[i],"value":round(float(row_df.iloc[0,i]),3),
          "shap_value":round(sv[i],4),
          "direction":"increases risk" if sv[i]>0 else "decreases risk"}
         for i in top]
    )


def _atp3(p):
    c = {"high_bmi":p.bmi>=30,"high_triglycerides":p.triglycerides>=150,
         "low_hdl":p.hdl_cholesterol<45,"high_bp":p.systolic_bp>=130,
         "high_glucose":p.fasting_glucose>=100}
    return c, int(sum(c.values()))


# ── Core prediction for each model ───────────────────────────────────────────
def _run_clinical(row: dict, patient: PatientInput) -> dict:
    X_raw = pd.DataFrame([row], columns=FEATURES_CLINICAL)
    X_sc  = pd.DataFrame(ml["scaler_clinical"].transform(X_raw), columns=FEATURES_CLINICAL)
    prob  = float(ml["model_clinical"].predict_proba(X_sc)[0][1])
    sv_raw= ml["explainer_clinical"].shap_values(X_sc)
    sv, top = _shap_top5(sv_raw, FEATURES_CLINICAL, X_sc)
    return {"prob": prob, "top_factors": top,
            "shap_values": {FEATURES_CLINICAL[i]: round(sv[i],4) for i in range(len(FEATURES_CLINICAL))}}


def _run_mirna(row: dict, patient: PatientInput) -> dict:
    X_raw = pd.DataFrame([row], columns=FEATURES_MIRNA)
    X_sc  = pd.DataFrame(ml["scaler_mirna"].transform(X_raw), columns=FEATURES_MIRNA)
    prob  = float(ml["model_mirna"].predict_proba(X_sc)[0][1])
    sv_raw= ml["explainer_mirna"].shap_values(X_sc)
    sv, top = _shap_top5(sv_raw, FEATURES_MIRNA, X_sc)
    return {"prob": prob, "top_factors": top,
            "shap_values": {FEATURES_MIRNA[i]: round(sv[i],4) for i in range(len(FEATURES_MIRNA))}}


def _predict_all(patient: PatientInput) -> dict:
    row  = _build_row(patient)
    clin = _run_clinical(row, patient)
    mir  = _run_mirna(row, patient)
    ens_prob = round(0.35*clin["prob"] + 0.65*mir["prob"], 4)

    criteria, n_met = _atp3(patient)

    def outcome(prob, top, sv, features, model_key):
        pred = 1 if prob >= 0.5 else 0
        risk = "Low" if prob < 0.35 else "Moderate" if prob < 0.65 else "High"
        meta = ml["metadata"][model_key]
        return {
            "prediction"      : pred,
            "label"           : "Has Metabolic Syndrome" if pred else "No Metabolic Syndrome",
            "probability"     : round(prob, 4),
            "risk_level"      : risk,
            "confidence_pct"  : round((prob if pred else 1-prob)*100, 1),
            "top_factors"     : top,
            "shap_values"     : sv,
            "model_name"      : meta["name"],
            "model_auc"       : meta["roc_auc"],
            "mirna_importance": meta.get("mirna_importance_pct", 0.0),
        }

    ens_top = sorted(
        mir["top_factors"] + [f for f in clin["top_factors"] if f["feature"] not in [x["feature"] for x in mir["top_factors"]]],
        key=lambda x: abs(x["shap_value"]), reverse=True
    )[:5]
    ens_sv  = {**clin["shap_values"], **mir["shap_values"]}

    return {
        "atp3_criteria"    : criteria,
        "atp3_criteria_met": n_met,
        "clinical"  : outcome(clin["prob"], clin["top_factors"], clin["shap_values"], FEATURES_CLINICAL, "clinical"),
        "mirna"     : outcome(mir["prob"],  mir["top_factors"],  mir["shap_values"],  FEATURES_MIRNA,    "mirna"),
        "ensemble"  : outcome(ens_prob,     ens_top,             ens_sv,              FEATURES_MIRNA,    "ensemble"),
    }


# ── Routes ────────────────────────────────────────────────────────────────────
@app.get("/", tags=["Health"])
def health_check():
    return {"status":"online","service":"MetSyn Predictor API","version":"3.0.0",
            "models":["clinical","mirna","ensemble"]}

@app.get("/models/info", tags=["Models"])
def models_info():
    return ml.get("metadata", {})

@app.post("/predict", tags=["Prediction"])
def predict(patient: PatientInput):
    """Returns predictions from all three models simultaneously."""
    try:
        return _predict_all(patient)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict/batch", tags=["Prediction"])
def predict_batch(batch: BatchInput):
    if len(batch.patients) > 100:
        raise HTTPException(400, "Max 100 patients per batch.")
    try:
        results = [_predict_all(p) for p in batch.patients]
        for key in ["clinical","mirna","ensemble"]:
            pos = sum(r[key]["prediction"] for r in results)
        return {"total":len(results), "results":results}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
