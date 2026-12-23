import pandas as pd
from pathlib import Path
RAW = Path(__file__).resolve().parent.parent / "raw" / "heart"

cols = ["age","sex","cp","trestbps","chol","fbs","restecg","thalach",
        "exang","oldpeak","slope","ca","thal","target"]
keep = ["age","sex","cp","trestbps","chol","fbs","restecg","thalach","exang","oldpeak"]
files = {"cleveland":"processed.cleveland.data","hungary":"processed.hungarian.data",
         "switzerland":"processed.switzerland.data","va":"processed.va.data"}
for s, f in files.items():
    d = pd.read_csv(RAW/f, header=None, names=cols, na_values=["?"])
    a = d[keep + ["target"]].dropna()                       # keep chol=0 as is
    b = d[keep + ["target"]].replace({"chol": {0: float("nan")}}).drop(columns="chol").dropna()
    print(f"{s:12s} rule A (10 features): {len(a):4d}  pos={int((a.target>0).sum()):3d} | "
          f"rule B (9 features, no chol): {len(b):4d}  pos={int((b.target>0).sum()):3d}")