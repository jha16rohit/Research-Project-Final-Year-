# prepare_heart.py  (version 3: reference-pool-only scaling; saves to the existing "processed" folder)
# Run from FINAL YEAR:  python data\data_preparation\prepare_heart.py

from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "processed"
OUT.mkdir(exist_ok=True)

NUMERIC = ["age", "trestbps", "chol", "thalach", "oldpeak"]

ZERO_MEANS_MISSING = ["chol", "trestbps"]

CATEGORY = {
    "cp": [1, 2, 3, 4],
    "restecg": [0, 1, 2]
}

BINARY = ["sex", "fbs", "exang"]

FEATURES = NUMERIC + BINARY + [
    f"{col}_{lv}"
    for col, levels in CATEGORY.items()
    for lv in levels
]

m = pd.read_csv(OUT / "heart_manifest.csv")

# STEP 1: Mark impossible zeros as missing

raw = m.copy()

for c in ZERO_MEANS_MISSING:
    raw[c] = raw[c].replace(0, np.nan)

n_filled = (
    raw[ZERO_MEANS_MISSING]
    .isna()
    .groupby(raw["site"])
    .sum()
)

# STEP 2: Learn statistics from the reference pool only

ref = raw[raw["split"] == "reference_pool"]

stats = {}

for c in NUMERIC:
    valid = ref[c].dropna()

    if valid.empty:
        raise ValueError(
            f"No valid reference-pool values for {c}"
        )

    std = float(valid.std(ddof=0))

    stats[c] = {
        "median": float(valid.median()),
        "mean": float(valid.mean()),
        "std": std if std > 0 else 1.0
    }

# STEP 3: Apply frozen statistics to every patient

ready = m[
    [
        "row_id",
        "site",
        "split",
        "y",
        "R1_balanced",
        "R2_proportional",
        "R3_skewed"
    ]
].copy()

for c in NUMERIC:
    filled = raw[c].fillna(stats[c]["median"])
    ready[c] = (
        filled - stats[c]["mean"]
    ) / stats[c]["std"]

for c in BINARY:
    ready[c] = m[c].astype(int)

# STEP 4: Encode categorical columns

for col, levels in CATEGORY.items():
    for lv in levels:
        ready[f"{col}_{lv}"] = (
            m[col] == lv
        ).astype(int)

# STEP 5: Validate prepared data

for col, levels in CATEGORY.items():
    assert (ready[[f"{col}_{lv}" for lv in levels]].sum(axis=1) == 1).all(), f"Unexpected {col} value"

if ready[FEATURES].isna().any().any():
    raise ValueError("Missing values remain in model features.")

if not np.isfinite(ready[FEATURES].to_numpy()).all():
    raise ValueError("Non-finite values found in model features.")

# STEP 6: Save generated files

ready.to_csv(
    OUT / "heart_ready.csv",
    index=False
)

with open(
    OUT / "scaler_stats.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(
        {
            "fitted_on": "reference_pool only",
            "numeric_scaling": stats,
            "zero_means_missing": ZERO_MEANS_MISSING,
            "features": FEATURES
        },
        f,
        indent=2
    )

dictionary = pd.DataFrame({
    "feature": [
        "age", "sex", "cp", "trestbps", "chol",
        "fbs", "restecg", "thalach", "exang",
        "oldpeak", "y"
    ],
    "meaning": [
        "age in years",
        "sex (1 = male, 0 = female)",
        "chest pain type (1 to 4)",
        "resting blood pressure (0 = missing, filled with reference median)",
        "serum cholesterol (0 = missing in Switzerland and part of VA, filled with reference median)",
        "fasting blood sugar above 120 (1 = yes)",
        "resting ECG result (0 to 2)",
        "maximum heart rate reached",
        "exercise-induced chest pain (1 = yes)",
        "ST depression after exercise",
        "target: 1 = heart disease present"
    ]
})

dictionary.to_csv(
    OUT / "data_dictionary.csv",
    index=False
)

# STEP 7: Print verification results

print("Model inputs:", len(FEATURES), FEATURES)

print("\nValues treated as missing and filled with the reference median (per hospital):")
print(n_filled.to_string())

print("\nFrozen numbers learned from the reference pool:")
print(pd.DataFrame(stats).T.round(3).to_string())

print("\nMean of scaled numeric columns on the reference pool (close to 0, not exact):")
print(
    ready[ready.split == "reference_pool"][NUMERIC]
    .mean()
    .round(3)
    .to_string()
)

print("\nAny missing values left?",
      bool(ready[FEATURES].isna().any().any()))

print("Dataset shape:", ready.shape)
print("Saved:", OUT / "heart_ready.csv")
print("Saved:", OUT / "scaler_stats.json")
print("Saved:", OUT / "data_dictionary.csv")