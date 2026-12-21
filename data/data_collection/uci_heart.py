"""Download the full UCI Heart Disease dataset and combine the four sites.
Needs: pip install pandas
"""
import io
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

URL = "https://archive.ics.uci.edu/static/public/45/heart+disease.zip"
OUT = Path("D:\\Assets\\final year\\dataset\\data\\heart_disease")
COLS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
        "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num"]
SITES = ["cleveland", "hungarian", "switzerland", "va"]

# 1. Download and extract everything
with urllib.request.urlopen(URL, timeout=60) as response:
    data = response.read()
zipfile.ZipFile(io.BytesIO(data)).extractall(OUT)
print(f"Extracted all files to {OUT.resolve()}")

# 2. Combine the four processed (14-column) files
frames = []
for site in SITES:
    path = next(OUT.rglob(f"processed.{site}.data"))
    df = pd.read_csv(path, names=COLS, na_values="?")
    df["site"] = site
    df["target"] = (df["num"] > 0).astype(int)
    print(f"{site}: {len(df)} rows")
    frames.append(df)

combined = pd.concat(frames, ignore_index=True)
combined.to_csv(OUT / "heart_all_sites.csv", index=False)
print(f"Saved {len(combined)} rows to {OUT / 'heart_all_sites.csv'}")