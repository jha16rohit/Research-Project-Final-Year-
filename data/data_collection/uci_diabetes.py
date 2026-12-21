from pathlib import Path
import pandas as pd
from ucimlrepo import fetch_ucirepo

out_dir = Path(__file__).resolve().parent.parent / "raw" / "cdc"
out_dir.mkdir(parents=True, exist_ok=True)

d = fetch_ucirepo(id=891)
df = pd.concat([d.data.features, d.data.targets], axis=1)
print(df.shape)  # expect (253680, 22)

df.to_csv(out_dir / "cdc_diabetes_full.csv", index=False)
df.sample(10000, random_state=2026).to_csv(out_dir / "cdc_diabetes_10k.csv", index=False)