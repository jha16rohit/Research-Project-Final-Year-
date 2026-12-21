# prepare_data.py
# PURPOSE: Turn the manifest into model-ready numbers.
#   1. Scale the numeric columns (fit ONLY on protected/training patients).
#   2. Turn the category columns (cp, restecg) into 0/1 columns.
#   3. Save the ready table, the scaling numbers, and a data dictionary.
# Run:  python .\prepare_data.py

import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "processed"

# Load the patient list made by make_split.py (each row already has a role)
m = pd.read_csv(OUT / "heart_manifest.csv")

# Columns that are real measurements (need scaling)
NUMERIC = ["age", "trestbps", "chol", "thalach", "oldpeak"]
# Columns that are categories (turned into separate 0/1 columns)
CATEGORY = {"cp": [1, 2, 3, 4], "restecg": [0, 1, 2]}   # fixed list of allowed values
# Columns that are already 0/1 (left unchanged)
BINARY = ["sex", "fbs", "exang"]

# ---------- STEP 1: learn mean and spread from training patients ONLY ----------
train = m[m["split"] == "protected"]
stats = {c: {"mean": float(train[c].mean()), "std": float(train[c].std(ddof=0))}
         for c in NUMERIC}

# Apply the same numbers to EVERY patient (train, reference, calibration, test)
ready = m[["row_id", "site", "split", "y", "R1_balanced", "R2_proportional", "R3_skewed"]].copy()
for c in NUMERIC:
    ready[c] = (m[c] - stats[c]["mean"]) / stats[c]["std"]   # (value - mean) / spread
for c in BINARY:
    ready[c] = m[c].astype(int)

# ---------- STEP 2: category columns -> 0/1 columns ----------
for col, levels in CATEGORY.items():
    for lv in levels:
        ready[f"{col}_{lv}"] = (m[col] == lv).astype(int)    # 1 if the patient has this value

# The final list of model inputs (the order never changes)
FEATURES = NUMERIC + BINARY + [f"{c}_{lv}" for c, lvs in CATEGORY.items() for lv in lvs]

# ---------- STEP 3: save everything ----------
ready.to_csv(OUT / "heart_ready.csv", index=False)
with open(OUT / "scaler_stats.json", "w") as f:
    json.dump({"numeric_scaling": stats, "features": FEATURES}, f, indent=2)

dictionary = pd.DataFrame({
    "feature": ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
                "thalach", "exang", "oldpeak", "y"],
    "meaning": ["age in years", "sex (1 = male, 0 = female)",
                "chest pain type (1 to 4)", "resting blood pressure",
                "serum cholesterol (0 = missing in Switzerland and part of VA)",
                "fasting blood sugar above 120 (1 = yes)", "resting ECG result (0 to 2)",
                "maximum heart rate reached", "exercise-induced chest pain (1 = yes)",
                "ST depression after exercise", "target: 1 = heart disease present"]})
dictionary.to_csv(OUT / "data_dictionary.csv", index=False)

# ---------- CHECKS ----------
print("Model inputs:", len(FEATURES), FEATURES)
print("Mean of scaled numeric columns on training data (should be ~0):")
print(ready[ready.split == "protected"][NUMERIC].mean().round(3).to_string())
print("Any missing values left?", bool(ready[FEATURES].isna().any().any()))
print("Saved:", OUT / "heart_ready.csv")