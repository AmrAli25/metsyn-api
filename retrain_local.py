"""
=============================================================
MetSyn Predictor — LOCAL RETRAIN SCRIPT
=============================================================
Run this ONCE inside your virtual environment:

    cd C:\\metsyn
    venv\\Scripts\\activate
    pip install scikit-learn xgboost shap pandas numpy joblib
    python retrain_local.py

This regenerates all .pkl files using YOUR local sklearn version,
eliminating the InconsistentVersionWarning permanently.

Output files (saved to the same folder as this script):
    model_clinical.pkl
    scaler_clinical.pkl
    model_mirna.pkl
    scaler_mirna.pkl
    models_metadata.json
=============================================================
"""

import os, sys, json, warnings
import numpy  as np
import pandas as pd
import joblib
warnings.filterwarnings("ignore")

# ── Check environment ─────────────────────────────────────────────────────────
import sklearn, xgboost
print("="*60)
print("MetSyn Predictor — Local Retrain")
print("="*60)
print(f"\n  Python      : {sys.version.split()[0]}")
print(f"  scikit-learn: {sklearn.__version__}")
print(f"  xgboost     : {xgboost.__version__}")
print(f"  numpy       : {np.__version__}")
print(f"  pandas      : {pd.__version__}")

from sklearn.model_selection  import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing    import StandardScaler
from sklearn.ensemble         import RandomForestClassifier
from sklearn.metrics          import (roc_auc_score, f1_score,
                                       accuracy_score, precision_score, recall_score)
from xgboost import XGBClassifier

np.random.seed(42)

# ── Feature lists ─────────────────────────────────────────────────────────────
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

# ── Research-calibrated miRNA reference values ────────────────────────────────
# Source: PMC8492848 | PMC11942408 | PMC8120467 | PMC12670128
MIRNA_REF = {
    # (healthy_mean, healthy_std, metsyn_mean, metsyn_std, direction)
    # direction: +1 = upregulated in MetSyn, -1 = downregulated
    "miR_122": (1.0, 0.22, 1.90, 0.45,  1),
    "miR_33":  (1.0, 0.18, 0.80, 0.15, -1),  # DOWNREGULATED in MetSyn
    "miR_21":  (1.0, 0.22, 2.10, 0.55,  1),
    "miR_103": (1.0, 0.22, 1.80, 0.40,  1),
    "miR_34a": (1.0, 0.22, 2.50, 0.65,  1),  # Strongest signal log2FC=3.29
}

# ── Simulate patient dataset ───────────────────────────────────────────────────
print("\n[1] Simulating patient dataset...")

# Locate the CSV — same folder as this script
script_dir = os.path.dirname(os.path.abspath(__file__))
csv_path   = os.path.join(script_dir, "kantesti_global_health_insights_2025_2026.csv")

if not os.path.exists(csv_path):
    # Try the metsyn folder
    alt = os.path.join(os.path.dirname(script_dir), "kantesti_global_health_insights_2025_2026.csv")
    if os.path.exists(alt):
        csv_path = alt
    else:
        print(f"\n  ERROR: CSV not found at {csv_path}")
        print("  Place kantesti_global_health_insights_2025_2026.csv in the same folder as this script.")
        sys.exit(1)

raw = pd.read_csv(csv_path)
print(f"  Loaded CSV: {raw.shape[0]} rows, {raw['country_name'].nunique()} countries")

pop_cols = [
    "avg_metabolic_risk_score","avg_cardiovascular_risk_score","avg_health_score",
    "avg_nutrient_score","avg_biomarkers_out_of_range","biomarker_abnormal_rate",
    "condition_inflammation_pct","condition_metabolic_syndrome_pct",
]
agg = raw[["country_name","period"] + pop_cols].copy()

records = []
for _, row in agg.iterrows():
    n    = 50
    prev = row["condition_metabolic_syndrome_pct"] / 100

    mr  = np.clip(np.random.normal(row["avg_metabolic_risk_score"],      8, n), 0, 100)
    cr  = np.clip(np.random.normal(row["avg_cardiovascular_risk_score"], 8, n), 0, 100)
    hs  = np.clip(np.random.normal(row["avg_health_score"],              8, n), 0, 100)
    ns  = np.clip(np.random.normal(row["avg_nutrient_score"],            8, n), 0, 100)
    boo = np.clip(np.random.normal(row["avg_biomarkers_out_of_range"],   1, n), 0, 15)
    ar  = np.clip(np.random.normal(row["biomarker_abnormal_rate"],    0.05, n), 0,  1)

    ldl  = np.clip(np.random.normal(130 + mr*0.4, 30, n), 50, 300)
    trig = np.clip(np.random.normal(150 + mr*0.6, 40, n), 50, 600)
    hba  = np.clip(np.random.normal(5.5 + mr*0.02,0.8,n), 4.0,12.0)
    gluc = np.clip(np.random.normal(95  + mr*0.5, 18, n), 60, 300)
    hdl  = np.clip(np.random.normal(55  - mr*0.2, 12, n), 20, 100)
    bmi  = np.clip(np.random.normal(26  + mr*0.08, 4, n), 16,  50)
    sbp  = np.clip(np.random.normal(120 + mr*0.4, 15, n), 80, 200)
    crp  = np.clip(np.random.normal(2   + row["condition_inflammation_pct"]*0.05,1.5,n),0,20)

    crit = ((bmi>=30).astype(int)+(trig>=150).astype(int)+
            (hdl<45).astype(int)+(sbp>=130).astype(int)+(gluc>=100).astype(int))
    has  = (((crit>=3).astype(float)*0.7+np.random.binomial(1,prev,n)*0.3)>=0.5).astype(int)
    mask = has.astype(bool)

    mir_v = {}
    for mir,(hm,hs2,mm,ms,d) in MIRNA_REF.items():
        v = np.where(mask,
                     np.clip(np.random.normal(mm,ms,n),0.1,6.0),
                     np.clip(np.random.normal(hm,hs2,n),0.1,6.0))
        if   mir=="miR_122": v += (ldl-100)/1500*d
        elif mir=="miR_33":  v += (45-hdl)/500*d
        elif mir=="miR_21":  v += crp/60*d
        elif mir=="miR_103": v += (hba-5.0)/30*d
        elif mir=="miR_34a": v += (bmi-22)/80*d
        mir_v[mir] = np.clip(v,0.1,6.0)

    comp = (
        (mir_v["miR_122"]>1.5).astype(float)*0.25 +
        (mir_v["miR_33"] <0.9).astype(float)*0.25 +
        (mir_v["miR_21"] >1.5).astype(float)*0.20 +
        (mir_v["miR_103"]>1.4).astype(float)*0.15 +
        (mir_v["miR_34a"]>1.5).astype(float)*0.15
    )

    for i in range(n):
        records.append({
            "ldl_cholesterol":round(float(ldl[i]),1),
            "triglycerides":  round(float(trig[i]),1),
            "hba1c":          round(float(hba[i]),2),
            "fasting_glucose":round(float(gluc[i]),1),
            "hdl_cholesterol":round(float(hdl[i]),1),
            "bmi":            round(float(bmi[i]),1),
            "systolic_bp":    round(float(sbp[i]),1),
            "crp":            round(float(crp[i]),2),
            "metabolic_risk_score":     round(float(mr[i]),1),
            "cardiovascular_risk_score":round(float(cr[i]),1),
            "health_score":             round(float(hs[i]),1),
            "nutrient_score":           round(float(ns[i]),1),
            "biomarkers_out_of_range":  round(float(boo[i]),1),
            "biomarker_abnormal_rate":  round(float(ar[i]),3),
            "miR_122": round(float(mir_v["miR_122"][i]),3),
            "miR_33":  round(float(mir_v["miR_33"][i]), 3),
            "miR_21":  round(float(mir_v["miR_21"][i]), 3),
            "miR_103": round(float(mir_v["miR_103"][i]),3),
            "miR_34a": round(float(mir_v["miR_34a"][i]),3),
            "mir_composite_score": round(float(comp[i]),3),
            "has_metabolic_syndrome": int(has[i]),
        })

df = pd.DataFrame(records)
print(f"  Patients: {len(df):,}  |  MetSyn positive: {df['has_metabolic_syndrome'].mean()*100:.1f}%")

# ── Train / test split ────────────────────────────────────────────────────────
X_full = df[FEATURES_MIRNA]
y      = df["has_metabolic_syndrome"]
X_tr, X_te, y_tr, y_te = train_test_split(X_full, y, test_size=0.2,
                                            random_state=42, stratify=y)

def metrics(yt, yp, ypr):
    return {
        "roc_auc" : round(float(roc_auc_score(yt, ypr)), 4),
        "f1"      : round(float(f1_score(yt, yp)),        4),
        "accuracy": round(float(accuracy_score(yt, yp)),   4),
        "precision":round(float(precision_score(yt, yp)),  4),
        "recall"  : round(float(recall_score(yt, yp)),     4),
    }

# ── MODEL A: Clinical Random Forest ──────────────────────────────────────────
print("\n[2] Training Clinical Random Forest...")
X_tr_c = X_tr[FEATURES_CLINICAL]
X_te_c = X_te[FEATURES_CLINICAL]

sc_c    = StandardScaler()
Xtr_cs  = pd.DataFrame(sc_c.fit_transform(X_tr_c), columns=FEATURES_CLINICAL)
Xte_cs  = pd.DataFrame(sc_c.transform(X_te_c),     columns=FEATURES_CLINICAL)

m_c = RandomForestClassifier(n_estimators=300, max_depth=8, random_state=42, n_jobs=-1)
m_c.fit(Xtr_cs, y_tr)

yp_c  = m_c.predict(Xte_cs)
ypr_c = m_c.predict_proba(Xte_cs)[:,1]
met_c = metrics(y_te, yp_c, ypr_c)
cv_c  = cross_val_score(m_c, Xtr_cs, y_tr,
                        cv=StratifiedKFold(5,shuffle=True,random_state=42),
                        scoring="roc_auc", n_jobs=-1)
met_c["cv_auc"] = round(float(cv_c.mean()),4)
met_c["cv_std"] = round(float(cv_c.std()), 4)
print(f"  AUC={met_c['roc_auc']}  F1={met_c['f1']}  CV={met_c['cv_auc']}±{met_c['cv_std']}")

joblib.dump(m_c,  os.path.join(script_dir, "model_clinical.pkl"))
joblib.dump(sc_c, os.path.join(script_dir, "scaler_clinical.pkl"))
print("  Saved: model_clinical.pkl + scaler_clinical.pkl")

# ── MODEL B: miRNA-Boosted XGBoost ────────────────────────────────────────────
print("\n[3] Training miRNA-Aware XGBoost...")
sc_m   = StandardScaler()
Xtr_ms = pd.DataFrame(sc_m.fit_transform(X_tr), columns=FEATURES_MIRNA)
Xte_ms = pd.DataFrame(sc_m.transform(X_te),     columns=FEATURES_MIRNA)

sw = ((X_tr["miR_122"]>1.5)|(X_tr["miR_33"]<0.9)|(X_tr["miR_21"]>1.5)|
      (X_tr["miR_103"]>1.4)|(X_tr["miR_34a"]>1.5)).astype(float)*2 + 1

m_m = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.08,
                     subsample=0.8, colsample_bytree=0.8, min_child_weight=3,
                     gamma=0.1, eval_metric="logloss", random_state=42, verbosity=0)
m_m.fit(Xtr_ms, y_tr, sample_weight=sw.values)

yp_m  = m_m.predict(Xte_ms)
ypr_m = m_m.predict_proba(Xte_ms)[:,1]
met_m = metrics(y_te, yp_m, ypr_m)
cv_m  = cross_val_score(m_m, Xtr_ms, y_tr,
                        cv=StratifiedKFold(5,shuffle=True,random_state=42),
                        scoring="roc_auc", n_jobs=-1)
met_m["cv_auc"] = round(float(cv_m.mean()),4)
met_m["cv_std"] = round(float(cv_m.std()), 4)

fi   = pd.Series(m_m.feature_importances_, index=FEATURES_MIRNA)
mi_p = float(fi[[f for f in FEATURES_MIRNA if "miR" in f]].sum())
cl_p = float(fi[[f for f in FEATURES_MIRNA if "miR" not in f]].sum())
met_m["mirna_importance_pct"] = round(mi_p/(mi_p+cl_p)*100, 1)
print(f"  AUC={met_m['roc_auc']}  F1={met_m['f1']}  CV={met_m['cv_auc']}±{met_m['cv_std']}")
print(f"  miRNA importance: {met_m['mirna_importance_pct']}%")

joblib.dump(m_m,  os.path.join(script_dir, "model_mirna.pkl"))
joblib.dump(sc_m, os.path.join(script_dir, "scaler_mirna.pkl"))
print("  Saved: model_mirna.pkl + scaler_mirna.pkl")

# ── MODEL C: Ensemble metrics ─────────────────────────────────────────────────
print("\n[4] Computing Ensemble metrics (35% Clinical + 65% miRNA)...")
ypr_e = 0.35*ypr_c + 0.65*ypr_m
yp_e  = (ypr_e >= 0.5).astype(int)
met_e = metrics(y_te, yp_e, ypr_e)
met_e["blend"]  = "35% Clinical RF + 65% miRNA XGBoost"
met_e["mirna_importance_pct"] = round(0.65 * met_m["mirna_importance_pct"], 1)
print(f"  AUC={met_e['roc_auc']}  F1={met_e['f1']}")

# ── Save metadata ──────────────────────────────────────────────────────────────
metadata = {
    "clinical": {
        "name": "Clinical Random Forest",
        "description": "14 clinical biomarkers only. High accuracy baseline. No miRNA required.",
        "features": FEATURES_CLINICAL,
        "n_features": len(FEATURES_CLINICAL),
        "mirna_importance_pct": 0.0,
        **met_c,
    },
    "mirna": {
        "name": "miRNA-Aware XGBoost",
        "description": "Research-calibrated miRNA. miR-33 DOWNREGULATED in MetSyn (PMC8492848). miR-34a strongest signal (log2FC=3.29, PMC12670128).",
        "features": FEATURES_MIRNA,
        "n_features": len(FEATURES_MIRNA),
        "mirna_thresholds": {
            "miR_122": {"cutoff":1.5,"direction":"above"},
            "miR_33":  {"cutoff":0.9,"direction":"below"},
            "miR_21":  {"cutoff":1.5,"direction":"above"},
            "miR_103": {"cutoff":1.4,"direction":"above"},
            "miR_34a": {"cutoff":1.5,"direction":"above"},
        },
        **met_m,
    },
    "ensemble": {
        "name": "Combined Ensemble",
        "description": "35% Clinical RF + 65% miRNA XGBoost. Recommended for full lab panel.",
        "features": FEATURES_MIRNA,
        "n_features": len(FEATURES_MIRNA),
        **met_e,
    },
}

meta_path = os.path.join(script_dir, "models_metadata.json")
with open(meta_path, "w") as f:
    json.dump(metadata, f, indent=2)
print(f"\n  Saved: models_metadata.json")

# ── Summary ───────────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("RETRAIN COMPLETE")
print("="*60)
print(f"\n  sklearn version in pkl files: {sklearn.__version__}")
print(f"\n  {'Model':<30} {'AUC':>8} {'F1':>8} {'miRNA%':>8}")
print("  " + "-"*54)
for k,m in metadata.items():
    print(f"  {m['name']:<30} {m['roc_auc']:>8.4f} {m['f1']:>8.4f} {m.get('mirna_importance_pct',0):>7.1f}%")

print(f"""
  Files saved to: {script_dir}
    model_clinical.pkl
    scaler_clinical.pkl
    model_mirna.pkl
    scaler_mirna.pkl
    models_metadata.json

  Restart the API:
    uvicorn app.main:app --reload --port 8000

  No more InconsistentVersionWarning.
""")
