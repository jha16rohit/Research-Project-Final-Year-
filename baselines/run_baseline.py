# run_baselines.py
# PURPOSE: Experiment E1 (baseline utility). No privacy noise, no attack.
# Three baselines, each repeated for 5 seeds:
#   centralized = all training patients pooled in one place (upper bound)
#   local_only  = each hospital trains alone, no sharing (lower bound)
#   fedavg      = federated averaging (what the real system does)
# Run from FINAL YEAR:  python -m baselines.run_baseline
#   (or from baselines:  python .\run_baselines.py)
# Output: results\e1_summary.csv  and  results\e1_per_site.csv

from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
import torch

from baselines.fl_common import (ROOT, SITES, load_heart, make_model, train_local, fedavg, evaluate)

SEEDS = [11, 22, 33, 44, 55]
ROUNDS, EPOCHS, LR, BATCH = 50, 1, 0.01, 8   # all from the plan: 50 rounds, 1 local epoch, lr 0.01 (pilot start), batch 8

<<<<<<< HEAD
OUT = PROJECT_ROOT / "data" / "results_v2"   # new results; old "results" stays untouched
=======
SEEDS = [11, 22, 33, 44, 55]
ROUNDS, EPOCHS, LR, BATCH = 50, 1, 0.01, 8

OUT = ROOT / "data" / "results_v2"
>>>>>>> 8c321cd7b2dd50f4135b240b32a17f8f4e29bfce
OUT.mkdir(parents=True, exist_ok=True)

data, feats = load_heart()
d = len(feats)
summary_rows, site_rows = [], []

for seed in SEEDS:
    # ---- centralized: pool everyone's training patients and train one model ----
    t0 = time.time()
    X = torch.cat([data[s]["train"][0] for s in SITES])
    y = torch.cat([data[s]["train"][1] for s in SITES])
    central = make_model(d, seed)
    train_local(central, X, y, epochs=ROUNDS * EPOCHS, lr=LR, batch_size=BATCH, seed=seed)
    runs = {"centralized": (evaluate(lambda s: central, data), time.time() - t0)}

    # ---- local only: one separate model per hospital, trained on its own data ----
    t0 = time.time()
    local_models = {}
    for s in SITES:
        m = make_model(d, seed)
        train_local(m, *data[s]["train"], epochs=ROUNDS * EPOCHS, lr=LR, batch_size=BATCH, seed=seed)
        local_models[s] = m
    runs["local_only"] = (evaluate(lambda s: local_models[s], data), time.time() - t0)

    # ---- fedavg: 50 rounds of train-locally-then-average ----
    t0 = time.time()
    fed = fedavg(data, d, ROUNDS, EPOCHS, LR, BATCH, seed)
    runs["fedavg"] = (evaluate(lambda s: fed, data), time.time() - t0)

    # ---- record everything ----
    for method, ((per_site, summ), secs) in runs.items():
        summary_rows.append({
            "run_id": f"E1-{method}-{seed}",
            "experiment": "E1",
            "method": method,
            "model": "logreg",
            "seed": seed,
            **summ,
            "runtime_s": round(secs, 2),
        })
        for s, m in per_site.items():
            site_rows.append({"method": method, "seed": seed, "site": s, **m})

summary = pd.DataFrame(summary_rows)
summary.to_csv(OUT / "e1_summary.csv", index=False)
pd.DataFrame(site_rows).to_csv(OUT / "e1_per_site.csv", index=False)

# ---- print a short table: average and spread over the 5 seeds ----
cols = ["worst_site_f1", "mean_f1", "worst_site_auc", "pooled_auc"]
print("\nE1 results (mean over 5 seeds, plus/minus standard deviation):")
print(summary.groupby("method")[cols].agg(["mean", "std"]).round(3).to_string())
print("\nPer-site F1 (mean over seeds):")
print(pd.DataFrame(site_rows).pivot_table(index="method", columns="site", values="f1").round(3).to_string())
print("\nSaved to", OUT)
