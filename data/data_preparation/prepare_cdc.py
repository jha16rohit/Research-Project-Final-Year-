# prepare_cdc.py  (version 3: public-reference-only scaling, real skew, 2 reference sets)
# PURPOSE: Turn the 10,000-row CDC diabetes sample into a federated dataset:
#   1. Share the patients out among 10 pretend hospitals, each with 1,000 patients.
#      Only the share of diabetic patients differs between hospitals.
#        kappa = 100 -> hospitals are similar (near-IID)
#        kappa = 10  -> hospitals are clearly different (non-IID)
#      NOTE: hospitals differ in LABEL rate only, not in their features.
#   2. Give each patient a role (protected / reference / calibration / test).
#   3. Pick two 100-patient reference sets:
#        R1_balanced : 10 from every hospital
#        R3_skewed   : 46 from the MOST UNUSUAL hospital (diabetic rate furthest
#                      from the overall rate) and 6 from each of the other nine
#      (A "proportional" set would be identical to balanced here because all
#       hospitals have the same size, so it is not built.)
#   4. Scale the numbers using the REFERENCE POOL only (the public set the server
#      holds), never the protected training data.
# Run:  python .\prepare_cdc.py
# Output: processed\cdc_kappa100_ready.csv, processed\cdc_kappa10_ready.csv
#         and a small processed\cdc_kappaXX_meta.json for each

import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# ---------- SETTINGS ----------
SEED = 2026
N_CLIENTS = 10                       # number of pretend hospitals
KAPPAS = [100, 10]                   # big = similar hospitals, small = different hospitals
TEST_FRAC, CALIB_FRAC, REF_FRAC = 0.20, 0.05, 0.05   # the rest is "protected" (training)
SKEW_MAIN, SKEW_OTHER = 46, 6        # 46 + 9 x 6 = 100 patients in the skewed set

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "processed"
OUT.mkdir(exist_ok=True)

# Columns that are numbers or ordered scales (these get scaled)
SCALE_COLS = ["BMI", "GenHlth", "MentHlth", "PhysHlth", "Age", "Education", "Income"]

df = pd.read_csv(ROOT / "raw" / "cdc" / "cdc_diabetes_10k.csv")
df["row_id"] = [f"cdc_{i:05d}" for i in range(len(df))]       # unique ID per patient
df["y"] = df["Diabetes_binary"].astype(int)                   # 1 = has diabetes
FEATURES = [c for c in df.columns if c not in ("Diabetes_binary", "y", "row_id")]


def take(frame, n, seed):
    """Remove n patients from 'frame'. Returns (what is left, the n removed).
    Keeps the diabetic / non-diabetic ratio similar when possible."""
    try:
        rest, part = train_test_split(frame, test_size=n, stratify=frame["y"], random_state=seed)
    except ValueError:                                        # a class is too rare to stratify
        rest, part = train_test_split(frame, test_size=n, random_state=seed)
    return rest, part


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

    rates = rng.beta(kappa * base, kappa * (1 - base), N_CLIENTS)
    pos = np.round(rates / rates.sum() * total_pos).astype(int)   # diabetic patients per client
    pos = np.clip(pos, 0, size)

    # fix any rounding drift so the total number of diabetic patients is exact
    diff = total_pos - pos.sum()
    while diff != 0:
        c = rng.integers(N_CLIENTS)
        if diff > 0 and pos[c] < size:
            pos[c] += 1; diff -= 1
        elif diff < 0 and pos[c] > 0:
            pos[c] -= 1; diff += 1

    pos_idx = np.where(y == 1)[0]; rng.shuffle(pos_idx)       # shuffled diabetic patients
    neg_idx = np.where(y == 0)[0]; rng.shuffle(neg_idx)       # shuffled non-diabetic patients
    clients, p_at, n_at = [], 0, 0
    for c in range(N_CLIENTS):
        n_neg = size - pos[c]
        clients.append(list(pos_idx[p_at:p_at + pos[c]]) + list(neg_idx[n_at:n_at + n_neg]))
        p_at += pos[c]; n_at += n_neg
    return clients


def draw_reference(manifest, counts, rng):
    """Pick patients from each client's reference pool. counts = wanted number per client.
    The draw keeps each client's diabetic share (so luck cannot make a reference set
    accidentally healthy or sick): positives and negatives are drawn separately."""
    flag = pd.Series(False, index=manifest.index)
    for c, k in enumerate(counts):
        pool = manifest[(manifest.client == c) & (manifest.split == "reference_pool")]
        k = min(int(k), len(pool))                            # cannot take more than exist
        if k == 0:
            continue
        pos_idx = pool.index[pool["y"] == 1]                  # diabetic patients in the pool
        neg_idx = pool.index[pool["y"] == 0]                  # non-diabetic patients in the pool
        n_pos = min(int(round(k * pool["y"].mean())), len(pos_idx))   # keep the pool's share
        n_neg = min(k - n_pos, len(neg_idx))
        chosen = list(rng.choice(pos_idx, n_pos, replace=False)) + \
                 list(rng.choice(neg_idx, n_neg, replace=False))
        flag.loc[chosen] = True
    return flag


for kappa in KAPPAS:
    rng = np.random.default_rng(SEED)
    parts = partition_equal_size(df["y"].to_numpy(), kappa, rng)

    # ---------- STEP 1 and 2: assign clients, then roles inside each client ----------
    frames = []
    for c, ids in enumerate(parts):
        sub = df.iloc[ids].copy()
        sub["client"] = c
        n = len(sub)
        rest, test = take(sub, int(n * TEST_FRAC), SEED)
        rest, calib = take(rest, int(n * CALIB_FRAC), SEED)
        rest, ref = take(rest, int(n * REF_FRAC), SEED)
        for role, part in [("test", test), ("calibration", calib),
                           ("reference_pool", ref), ("protected", rest)]:
            part = part.copy()
            part["split"] = role
            frames.append(part)
    m = pd.concat(frames, ignore_index=True)

    # ---------- STEP 3: two reference sets of 100 patients ----------
    rates = m.groupby("client")["y"].mean()                   # diabetic rate of each client
    overall = m["y"].mean()
    skew_client = int((rates - overall).abs().idxmax())       # the most unusual client
    balanced = np.full(N_CLIENTS, 10)                         # 10 from every client
    skewed = np.full(N_CLIENTS, SKEW_OTHER)                   # 6 from each other client ...
    skewed[skew_client] = SKEW_MAIN                           # ... and 46 from the unusual one
    m["R1_balanced"] = draw_reference(m, balanced, rng)
    m["R3_skewed"] = draw_reference(m, skewed, rng)

    # ---------- STEP 4: scale using the REFERENCE POOL only ----------
    ref_pool = m[m.split == "reference_pool"]
    stats = {}
    for col in SCALE_COLS:
        mean, std = float(ref_pool[col].mean()), float(ref_pool[col].std(ddof=0))
        std = std if std > 0 else 1.0                         # guard against a constant column
        stats[col] = {"mean": mean, "std": std}
        m[col] = (m[col] - mean) / std

    keep = ["row_id", "client", "split", "y", "R1_balanced", "R3_skewed"] + FEATURES
    name = f"cdc_kappa{kappa}_ready.csv"
    m[keep].to_csv(OUT / name, index=False)
    with open(OUT / f"cdc_kappa{kappa}_meta.json", "w") as f:
        json.dump({"kappa": kappa, "skew_client": skew_client,
                   "skew_client_rate": round(float(rates[skew_client]), 4),
                   "overall_rate": round(float(overall), 4),
                   "scaling_fitted_on": "reference_pool only", "scaling": stats}, f, indent=2)

    # ---------- CHECKS ----------
    print(f"\n===== kappa = {kappa}  ->  {name} =====")
    summary = m.groupby("client").agg(patients=("y", "size"), diabetic_rate=("y", "mean"))
    print(summary.round(3).to_string())
    print("Patients per role:", m["split"].value_counts().to_dict())
    print("Reference sets:", m[["R1_balanced", "R3_skewed"]].sum().to_dict())
    print(f"Skewed set leans on client {skew_client}: its diabetic rate is "
          f"{rates[skew_client]:.3f} versus {overall:.3f} overall")
    for r in ("R1_balanced", "R3_skewed"):
        print(f"  diabetic rate inside {r}: {m[m[r]]['y'].mean():.3f}")
    assert m["row_id"].is_unique and len(m) == len(df)
    print("Any missing values?", bool(m[FEATURES].isna().any().any()))
