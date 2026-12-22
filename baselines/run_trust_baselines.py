# run_trust_baselines.py
# PURPOSE: Finish T13 and the trust-method part of E1.
# Runs the five server rules from aggregators.py in federated training with
#   NO attacker and NO privacy noise (setting P0), reference condition R1 (balanced),
# so we can see (a) how much accuracy each rule costs and (b) how often each rule
# rejects or down-weights HONEST hospitals even when nobody is cheating.
#
#   fedavg           reference point (everyone counts by size)
#   median           coordinate-wise median
#   trimmed_mean     drop highest and lowest value per coordinate
#   fltrust          cosine trust against a root update trained on the reference records
#   zeno_b1          Zeno dropping the worst 1 hospital (forced honest rejection of 25%)
#   zeno_b0          Zeno keeping everyone (diagnostic)
#
# Run from FINAL YEAR:  python -m baselines.run_trust_baselines
# Output: data\results\e1_trust_summary.csv, e1_trust_per_site.csv, e1_trust_weights.csv

import copy
import json
import sys
import time
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from baselines.fl_common import SITES, PROC, load_heart, make_model, train_local, evaluate
from baselines import aggregators as A

warnings.filterwarnings("ignore", category=UserWarning)

# ---------- SETTINGS (from the plan) ----------
SEEDS = [11, 22, 33, 44, 55]
ROUNDS, EPOCHS, LR, BATCH = 50, 1, 0.01, 8
REFERENCE = "R1_balanced"          # which 24-record reference set the server uses
RHO = 5e-5                         # Zeno norm-penalty weight (NOT tuned yet; see printed check)
METHODS = ["fedavg", "median", "trimmed_mean", "fltrust", "zeno_b1", "zeno_b0"]

OUT = PROJECT_ROOT / "data" / "results"
OUT.mkdir(parents=True, exist_ok=True)


def load_reference(condition):
    """The server's public reference records for one reference condition."""
    df = pd.read_csv(PROC / "heart_ready.csv")
    feats = json.load(open(PROC / "scaler_stats.json"))["features"]
    ref = df[df[condition].astype(bool)]
    return (ref[feats].to_numpy(dtype=np.float32), ref["y"].to_numpy(dtype=np.float32))


def make_ref_loss(Xr, yr):
    """Logistic loss on the reference records for a flat parameter vector [weights..., bias]."""
    X, y = Xr.astype(np.float64), yr.astype(np.float64)
    def loss(params):
        z = X @ params[:-1] + params[-1]
        return float(np.mean(np.logaddexp(0.0, z) - y * z))
    return loss


def flat(model):
    return parameters_to_vector(model.parameters()).detach().numpy().astype(np.float64).copy()


def run_one(method, data, d, seed, ref):
    Xr, yr = ref
    Xr_t, yr_t = torch.tensor(Xr), torch.tensor(yr)
    ref_loss = make_ref_loss(Xr, yr)
    counts = np.array([len(data[s]["train"][0]) for s in SITES], dtype=float)
    model = make_model(d, seed)
    weight_log, flag_log = [], {"all_zero_trust": 0, "root_zero_norm": 0}
    dec, pen = [], []

    for r in range(ROUNDS):
        g = flat(model)                                   # the model the server sends out
        deltas = []
        for s in SITES:                                   # each hospital trains locally
            local = copy.deepcopy(model)
            X, y = data[s]["train"]
            train_local(local, X, y, EPOCHS, LR, BATCH, seed * 1000 + r)
            deltas.append(flat(local) - g)                # what the hospital sends back
        deltas = np.stack(deltas)

        if method == "fedavg":
            res = A.fedavg(deltas, counts)
        elif method == "median":
            res = A.coord_median(deltas)
        elif method == "trimmed_mean":
            res = A.trimmed_mean(deltas, trim=1)
        elif method == "fltrust":
            root_model = copy.deepcopy(model)             # server trains on reference records
            train_local(root_model, Xr_t, yr_t, EPOCHS, LR, BATCH, seed * 1000 + r)
            res = A.fltrust(deltas, flat(root_model) - g)
        elif method in ("zeno_b1", "zeno_b0"):
            res = A.zeno(deltas, ref_loss, g, b=1 if method == "zeno_b1" else 0, rho=RHO, lr=LR)
            dec.append(np.median(np.abs(res.flags["decrease"])))
            pen.append(np.median(res.flags["penalty"]))
        else:
            raise ValueError(method)

        for k in flag_log:
            flag_log[k] += int(bool(res.flags.get(k)))
        if res.weights is not None:
            weight_log.append(res.weights)
        vector_to_parameters(torch.tensor(g + res.delta, dtype=torch.float32), model.parameters())

    W = np.array(weight_log) if weight_log else None      # rounds x hospitals
    return model, W, counts, flag_log, (np.mean(dec) if dec else None, np.mean(pen) if pen else None)


if __name__ == "__main__":
    data, feats = load_heart()
    d = len(feats)
    ref = load_reference(REFERENCE)
    print(f"Reference set {REFERENCE}: {len(ref[0])} records, {int(ref[1].sum())} positive")
    summ_rows, site_rows, weight_rows = [], [], []

    for method in METHODS:
        for seed in SEEDS:
            t0 = time.time()
            model, W, counts, flags, (dec, pen) = run_one(method, data, d, seed, ref)
            per_site, summ = evaluate(lambda s: model, data)
            row = {"run_id": f"T13-{method}-{seed}", "experiment": "E1-trust", "method": method,
                   "reference": REFERENCE, "dp": "off", "attack": "none", "seed": seed, **summ,
                   "runtime_s": round(time.time() - t0, 1),
                   "rounds_all_zero_trust": flags["all_zero_trust"],
                   "rounds_root_zero_norm": flags["root_zero_norm"],
                   "zeno_median_decrease": dec, "zeno_median_penalty": pen}
            if W is not None:                              # honest rejection / attenuation
                rej = A.rejected(W)                         # rounds x hospitals, True = weight 0
                row["honest_frr"] = float(rej.mean())
                att = np.array([A.attenuation(w, counts) for w in W])
                for i, s in enumerate(SITES):
                    weight_rows.append({"method": method, "seed": seed, "site": s,
                                        "zero_weight_rate": float(rej[:, i].mean()),
                                        "mean_weight": float(W[:, i].mean()),
                                        "mean_attenuation": float(att[:, i].mean()),
                                        "fedavg_share": float(counts[i] / counts.sum())})
            else:
                row["honest_frr"] = np.nan                  # median / trimmed mean: no weights
            summ_rows.append(row)
            for s, m in per_site.items():
                site_rows.append({"method": method, "seed": seed, "site": s, **m})
        print(f"finished {method}", flush=True)

    summary = pd.DataFrame(summ_rows)
    summary.to_csv(OUT / "e1_trust_summary.csv", index=False)
    pd.DataFrame(site_rows).to_csv(OUT / "e1_trust_per_site.csv", index=False)
    wdf = pd.DataFrame(weight_rows)
    wdf.to_csv(OUT / "e1_trust_weights.csv", index=False)

    cols = ["worst_site_f1", "mean_f1", "worst_site_auc", "pooled_auc"]
    print("\n1) Utility, no attacker, no privacy (mean and std over seeds):")
    print(summary.groupby("method", sort=False)[cols].agg(["mean", "std"]).round(3).to_string())
    print("\n2) Honest hospitals rejected (weight exactly 0), share of all hospital-rounds:")
    print(summary.groupby("method", sort=False)["honest_frr"].mean().round(3).to_string())
    print("\n3) How often each hospital got weight 0 (mean over seeds):")
    print(wdf.pivot_table(index="method", columns="site", values="zero_weight_rate").reindex(METHODS).dropna(how="all").round(3).to_string())
    print("\n4) Mean attenuation = weight / FedAvg share (1.0 = same as FedAvg):")
    print(wdf.pivot_table(index="method", columns="site", values="mean_attenuation").reindex(METHODS).dropna(how="all").round(2).to_string())
    print("\n5) FLTrust fallback rounds (zero update), mean per run:",
          summary[summary.method == "fltrust"][["rounds_all_zero_trust", "rounds_root_zero_norm"]].mean().round(1).to_dict())
    z = summary[summary.method.str.startswith("zeno")].groupby("method")[["zeno_median_decrease", "zeno_median_penalty"]].mean()
    print("\n6) Zeno check (loss decrease vs norm penalty; penalty should not dwarf the decrease):")
    print(z.to_string())
    print("\nSaved to", OUT)
