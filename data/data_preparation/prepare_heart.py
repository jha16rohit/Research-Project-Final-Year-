# prepare_heart.py   (version 2: public-reference-only scaling and imputation)
# PURPOSE: Turn the manifest into model-ready numbers.
#   1. Mark impossible zeros (cholesterol = 0, blood pressure = 0) as MISSING.
#   2. Learn the scaling numbers (mean, spread) and the fill-in values (medians)
#      from the REFERENCE POOL ONLY. The reference pool is the small public set the
#      server already holds, so no private hospital data is pooled to compute them.
#   3. Apply those same frozen numbers to every patient (train, reference,
#      calibration, test). Nothing is fitted on protected or test patients.
#   4. Turn the category columns (cp, restecg) into 0/1 columns.
#   5. Save the ready table, the frozen numbers and a data dictionary.
# Run:  python .\prepare_data.py

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "processed"
OUT.mkdir(exist_ok=True)

# Columns that are numbers or ordered scales (these get scaled)
SCALE_COLS = ["BMI", "GenHlth", "MentHlth", "PhysHlth", "Age", "Education", "Income"]

# Columns that are real measurements (need scaling)
NUMERIC = ["age", "trestbps", "chol", "thalach", "oldpeak"]
# Columns where a value of 0 is impossible, so 0 really means "not recorded"
ZERO_MEANS_MISSING = ["chol", "trestbps"]
# Columns that are categories (turned into separate 0/1 columns)
CATEGORY = {"cp": [1, 2, 3, 4], "restecg": [0, 1, 2]}   # fixed list of allowed values
# Columns that are already 0/1 (left unchanged)
BINARY = ["sex", "fbs", "exang"]

# ---------- STEP 1: mark impossible zeros as missing ----------
raw = m.copy()
for c in ZERO_MEANS_MISSING:
    raw[c] = raw[c].replace(0, np.nan)
n_filled = raw[ZERO_MEANS_MISSING].isna().groupby(raw["site"]).sum()   # for the report

# ---------- STEP 2: learn the numbers from the REFERENCE POOL only ----------
ref = raw[raw["split"] == "reference_pool"]
stats = {}
for c in NUMERIC:
    valid = ref[c].dropna()                       # ignore missing values when learning
    std = float(valid.std(ddof=0))
    stats[c] = {"median": float(valid.median()),  # used to fill gaps
                "mean": float(valid.mean()),
                "std": std if std > 0 else 1.0}   # guard against a constant column

# ---------- STEP 3: apply the frozen numbers to EVERY patient ----------
ready = m[["row_id", "site", "split", "y", "R1_balanced", "R2_proportional", "R3_skewed"]].copy()
for c in NUMERIC:
    filled = raw[c].fillna(stats[c]["median"])                     # gap -> reference median
    ready[c] = (filled - stats[c]["mean"]) / stats[c]["std"]       # (value - mean) / spread
for c in BINARY:
    ready[c] = m[c].astype(int)

# ---------- STEP 4: category columns -> 0/1 columns ----------
for col, levels in CATEGORY.items():
    for lv in levels:
        ready[f"{col}_{lv}"] = (m[col] == lv).astype(int)    # 1 if the patient has this value

def partition_equal_size(y, kappa, rng):
    """Give every client the same number of patients but a different diabetic rate.
    Step 1: draw one random diabetic rate per client (Beta distribution around the
            overall rate; small kappa = rates spread far apart).
    Step 2: turn the rates into patient counts that add up to the real totals.
    Step 3: hand out the patients."""
    n = len(y)
    size = n // N_CLIENTS                                     # patients per client (1000)
    total_pos = int(y.sum())
    base = y.mean()                                           # overall diabetic rate (~0.139)

# ---------- STEP 5: save everything ----------
ready.to_csv(OUT / "heart_ready.csv", index=False)
with open(OUT / "scaler_stats.json", "w") as f:
    json.dump({"fitted_on": "reference_pool only", "numeric_scaling": stats,
               "zero_means_missing": ZERO_MEANS_MISSING, "features": FEATURES}, f, indent=2)

dictionary = pd.DataFrame({
    "feature": ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
                "thalach", "exang", "oldpeak", "y"],
    "meaning": ["age in years", "sex (1 = male, 0 = female)",
                "chest pain type (1 to 4)",
                "resting blood pressure (0 = missing, filled with reference median)",
                "serum cholesterol (0 = missing in Switzerland and part of VA, filled with reference median)",
                "fasting blood sugar above 120 (1 = yes)", "resting ECG result (0 to 2)",
                "maximum heart rate reached", "exercise-induced chest pain (1 = yes)",
                "ST depression after exercise", "target: 1 = heart disease present"]})
dictionary.to_csv(OUT / "data_dictionary.csv", index=False)

# ---------- CHECKS ----------
print("Model inputs:", len(FEATURES), FEATURES)
print("\nValues treated as missing and filled with the reference median (per hospital):")
print(n_filled.to_string())
print("\nFrozen numbers learned from the reference pool:")
print(pd.DataFrame(stats).T.round(3).to_string())
print("\nMean of scaled numeric columns on the reference pool (close to 0, not exact):")
print(ready[ready.split == "reference_pool"][NUMERIC].mean().round(3).to_string())
print("\nAny missing values left?", bool(ready[FEATURES].isna().any().any()))
print("Saved:", OUT / "heart_ready.csv")
