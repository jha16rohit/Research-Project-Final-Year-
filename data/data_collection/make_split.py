# make_splits.py
# PURPOSE: Decide, once and for all, which patient is used for what
# (train / reference / calibration / test) and save that list to a CSV.
# Run:  python .\make_splits.py

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# ---------- SETTINGS (change only if the plan changes) ----------
SEED = 2026                       # fixed seed so everyone gets the same split
ROOT = Path(__file__).resolve().parent.parent   # folder this script lives in
RAW = ROOT / "raw" / "heart"      # where the 4 hospital files are
OUT = ROOT / "processed"          # where the result is saved
OUT.mkdir(exist_ok=True)          # create "processed" if it doesn't exist

# Column names of the raw UCI files (the files have no header row)
COLS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach",
        "exang", "oldpeak", "slope", "ca", "thal", "target"]

# The 10 columns we keep (ca, slope, thal are almost empty, so we drop them)
KEEP = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach",
        "exang", "oldpeak"]

# hospital name -> its raw file
FILES = {"cleveland": "processed.cleveland.data",
         "hungary": "processed.hungarian.data",
         "switzerland": "processed.switzerland.data",
         "va": "processed.va.data"}

# How many patients of each hospital go to: (test, calibration, reference).
# Whatever is left over becomes "protected" (the local training data).
SIZES = {"cleveland": (104, 20, 40), "hungary": (89, 18, 34),
         "switzerland": (16, 3, 6), "va": (45, 8, 17)}

# The three reference sets (24 patients each): how many come from each hospital
REF = {"R1_balanced":     {"cleveland": 6,  "hungary": 6, "switzerland": 6, "va": 6},
       "R2_proportional": {"cleveland": 10, "hungary": 9, "switzerland": 1, "va": 4},
       "R3_skewed":       {"cleveland": 18, "hungary": 2, "switzerland": 2, "va": 2}}


def take(df, n, seed):
    """Remove n patients from df and return (what is left, the n removed).
    It tries to keep the sick/healthy ratio the same in both parts.
    If one class is too rare for that (Switzerland), it picks randomly."""
    try:
        rest, part = train_test_split(df, test_size=n, stratify=df["y"], random_state=seed)
    except ValueError:
        rest, part = train_test_split(df, test_size=n, random_state=seed)
    return rest, part


# ---------- STEP 1: load, clean and assign a role to each patient ----------
frames = []
for site, filename in FILES.items():
    d = pd.read_csv(RAW / filename, header=None, names=COLS, na_values=["?"])  # "?" = missing
    d = d[KEEP + ["target"]].dropna().copy()     # keep 10 columns, drop rows with a gap
    d["y"] = (d["target"] > 0).astype(int)       # 1 = heart disease, 0 = healthy
    d = d.drop(columns="target")
    d["site"] = site                             # remember the hospital
    d["row_id"] = [f"{site}_{i:03d}" for i in range(len(d))]   # unique ID per patient

    n_test, n_calib, n_ref = SIZES[site]
    rest, test = take(d, n_test, SEED)           # first set aside the test patients
    rest, calib = take(rest, n_calib, SEED)      # then the calibration patients
    rest, ref = take(rest, n_ref, SEED)          # then the reference pool
    protected = rest                             # everyone left trains locally

    for role, part in [("test", test), ("calibration", calib),
                       ("reference_pool", ref), ("protected", protected)]:
        part = part.copy()
        part["split"] = role                     # write the role next to each patient
        frames.append(part)

manifest = pd.concat(frames, ignore_index=True)  # one big table, all hospitals

# ---------- STEP 2: pick the three 24-patient reference sets ----------
rng = np.random.default_rng(SEED)
for cond, per_site in REF.items():
    manifest[cond] = False                       # new True/False column per reference set
    for site, k in per_site.items():
        pool = manifest[(manifest.site == site) & (manifest.split == "reference_pool")].index
        chosen = rng.choice(pool, size=k, replace=False)   # k random patients from the pool
        manifest.loc[chosen, cond] = True        # mark them as part of this set

# ---------- STEP 3: save and print a summary to check ----------
manifest.to_csv(OUT / "heart_manifest.csv", index=False)

print("Patients per hospital and role:")
print(manifest.pivot_table(index="site", columns="split", values="row_id",
                           aggfunc="count", margins=True))
print("\nSick patients (y=1) per hospital and role:")
print(manifest.pivot_table(index="site", columns="split", values="y",
                           aggfunc="sum", margins=True))
print("\nPatients in each reference set:")
print(manifest[list(REF)].sum().to_string())

# Safety checks: the script stops with an error if the plan's numbers don't match
assert len(manifest) == 740
assert (manifest.split == "test").sum() == 254
assert (manifest.split == "protected").sum() == 340
assert (manifest.split == "calibration").sum() == 49
assert (manifest.split == "reference_pool").sum() == 97
print("\nAll checks passed. Saved:", OUT / "heart_manifest.csv")
