from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "raw"

HEART_COLS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach",
              "exang", "oldpeak", "slope", "ca", "thal", "target"]
HEART_FILES = {                      # site -> (file name, expected raw rows)
    "cleveland":   ("processed.cleveland.data", 303),
    "hungary":     ("processed.hungarian.data", 294),
    "switzerland": ("processed.switzerland.data", 123),
    "va":          ("processed.va.data", 200),
}
CDC_COLS = ["HighBP", "HighChol", "CholCheck", "BMI", "Smoker", "Stroke",
            "HeartDiseaseorAttack", "PhysActivity", "Fruits", "Veggies",
            "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost", "GenHlth",
            "MentHlth", "PhysHlth", "DiffWalk", "Sex", "Age", "Education",
            "Income", "Diabetes_binary"]

problems = []

def check(ok, msg):
    print(("  PASS  " if ok else "  FAIL  ") + msg)
    if not ok:
        problems.append(msg)

# ---------- folder inventory ----------
print(f"\n== Files under {RAW} ==")
if not RAW.exists():
    print("  raw folder not found"); raise SystemExit(1)
for p in sorted(RAW.rglob("*")):
    if p.is_file():
        print(f"  {str(p.relative_to(RAW)):55s} {p.stat().st_size/1024:10.1f} KB")

# ---------- heart ----------
print("\n== Heart disease (4 hospitals) ==")
frames = []
for site, (fname, expected) in HEART_FILES.items():
    f = RAW / "heart" / fname
    if not f.exists():
        check(False, f"{site}: {fname} missing"); continue
    df = pd.read_csv(f, header=None, names=HEART_COLS, na_values=["?", "-9", -9])
    df["site"] = site
    frames.append(df)
    complete = df.dropna()
    print(f"\n  [{site}] raw={len(df)}  complete rows={len(complete)}  "
          f"positives(target>0)={int((df['target'] > 0).sum())}")
    miss = df[HEART_COLS].isna().sum()
    print("   missing per column:", {k: int(v) for k, v in miss.items() if v})
    print("   chol == 0 rows:", int((df['chol'] == 0).sum()),
          "| trestbps == 0 rows:", int((df['trestbps'] == 0).sum()))
    check(len(df) == expected, f"{site}: raw rows {len(df)} (expected {expected})")
    check(df.shape[1] - 1 == 14, f"{site}: 14 attribute columns present")

if frames:
    all_h = pd.concat(frames, ignore_index=True)
    check(len(all_h) == 920, f"heart total raw rows {len(all_h)} (expected 920)")
    print("\n  Complete rows per site (candidate counts for the split manifest):")
    print(all_h.dropna().groupby("site").size().to_string())

combined = RAW / "heart_disease" / "heart_all_sites.csv"
alt = [p for p in (RAW / "heart_disease").rglob("*.csv")] if (RAW / "heart_disease").exists() else []
print("\n  Combined csv in raw/heart_disease:", [p.name for p in alt] or "none (optional)")

# ---------- CDC ----------
print("\n== CDC Diabetes Health Indicators ==")
full = RAW / "cdc" / "cdc_diabetes_full.csv"
small = RAW / "cdc" / "cdc_diabetes_10k.csv"
if full.exists():
    cdc = pd.read_csv(full)
    check(cdc.shape == (253680, 22), f"full shape {cdc.shape} (expected (253680, 22))")
    missing_cols = [c for c in CDC_COLS if c not in cdc.columns]
    check(not missing_cols, f"all 22 expected columns present {missing_cols or ''}")
    check(int(cdc.isna().sum().sum()) == 0, "no missing values")
    if "Diabetes_binary" in cdc:
        print(f"  positives: {int(cdc['Diabetes_binary'].sum())}  "
              f"rate: {cdc['Diabetes_binary'].mean():.3f}  (expected about 0.139)")
else:
    check(False, "cdc_diabetes_full.csv missing")
if small.exists():
    s = pd.read_csv(small)
    check(len(s) == 10000, f"10k subset has {len(s)} rows")
    check(list(s.columns) == list(cdc.columns), "10k subset columns match full file")
    print(f"  10k subset positive rate: {s['Diabetes_binary'].mean():.3f}")
else:
    check(False, "cdc_diabetes_10k.csv missing")

# ---------- verdict ----------
print("\n== Summary ==")
print("All checks passed." if not problems else f"{len(problems)} problem(s):\n  - " + "\n  - ".join(problems))