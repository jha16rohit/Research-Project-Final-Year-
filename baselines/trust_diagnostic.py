# trust_diagnostic.py
# PURPOSE (two jobs, one script):
#   PART 1 - learning-rate pilot. Tries lr = 0.005, 0.01, 0.05 using ONLY the public
#            calibration data (never the test data). Prints a table so you can pick one.
#   PART 2 - trust-score diagnostic. Watches how the server's "trust" in each hospital
#            changes when noise is added or the reference set is biased.
#            It only OBSERVES: training is ordinary DP-FedAvg (same as dp_pilot.py);
#            the trust score is calculated every round but not used to change anything.
#
# Trust score (FLTrust style): for every hospital and round
#   cosine = similarity between the hospital's update and a "reference update".
#   The reference update = one local training round on the server's public reference
#   set (R1_balanced / R2_proportional / R3_skewed), starting from the same global model.
#   cosine near 1 = same direction (trusted); <= 0 = opposite or unrelated (zero trust).
#
# Run from the project folder:
#   python -m baselines.trust_diagnostic              (both parts)
#   python -m baselines.trust_diagnostic --only lr    (only the learning-rate pilot)
#   python -m baselines.trust_diagnostic --only diag  (only the trust diagnostic)
#   python -m baselines.trust_diagnostic --quick      (2 seeds, 5 rounds: a fast test)
# Output (only in data\results_v3): lr_pilot.csv, trust_diag_rounds.csv, trust_diag_summary.csv

import argparse
import copy
import sys
import time
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch import nn

warnings.filterwarnings("ignore", category=UserWarning)

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from baselines import dp_pilot
from baselines.dp_pilot import DPClient
from baselines.fl_common import SITES, load_heart, load_reference, make_model, train_local

# ---------- SETTINGS ----------
PILOT_SEEDS = [1, 2, 3, 4, 5]          # lr pilot uses its OWN seeds, not the final ones
FINAL_SEEDS = [11, 22, 33, 44, 55]     # the diagnostic uses the final seed list
LR_GRID = [0.005, 0.01, 0.05]
DIAG_LR = 0.01                         # change to the value you choose after the lr pilot
CONDITIONS = {"clip_only": None, "eps8": 8.0, "eps4": 4.0}
REFS = ["R1_balanced", "R2_proportional", "R3_skewed"]
WARMUP = 10                            # the summary ignores rounds 1-10 (start-up swings)
ROUNDS, EPOCHS, BATCH = dp_pilot.ROUNDS, dp_pilot.EPOCHS, dp_pilot.BATCH

OUT = PROJECT_ROOT / "data" / "results_v3"
OUT.mkdir(parents=True, exist_ok=True)
LOSS = nn.BCEWithLogitsLoss()


def flat(state):
    """Turn model weights into one long vector."""
    return torch.cat([state[k].flatten() for k in sorted(state)])


def train_dp_fedavg(eps, seed, lr, data, d, refs=None):
    """Ordinary DP-FedAvg (same as dp_pilot). If refs is given, also record the
    trust diagnostics every round. Returns the final global model and the rows."""
    dp_pilot.LR = lr                                  # DPClient reads this when it is built
    clients = {s: DPClient(*data[s]["train"], d, eps, seed * 10 + i)
               for i, s in enumerate(SITES)}
    gmodel = make_model(d, seed)
    sizes = np.array([len(data[s]["train"][0]) for s in SITES], dtype=float)
    w = sizes / sizes.sum()
    rows = []
    for r in range(ROUNDS):
        g_state = {k: v.clone() for k, v in gmodel.state_dict().items()}
        g_flat = flat(g_state)
        states = [clients[s].train_round(g_state) for s in SITES]
        if refs:
            root = {}
            for name, (Xr, yr, _) in refs.items():    # server's own update, public data only
                m = copy.deepcopy(gmodel)
                train_local(m, Xr, yr, EPOCHS, lr, BATCH, seed * 1000 + r)
                root[name] = flat(m.state_dict()) - g_flat
            for i, s in enumerate(SITES):
                delta = flat(states[i]) - g_flat      # what hospital s sent this round
                for name, rd in root.items():
                    cos = float(torch.dot(delta, rd) / (delta.norm() * rd.norm() + 1e-12))
                    rows.append({"condition": "", "seed": seed, "round": r + 1, "site": s,
                                 "ref": name, "cosine": cos,
                                 "update_norm": float(delta.norm()),
                                 "norm_ratio": float(delta.norm() / (rd.norm() + 1e-12))})
        avg = {k: sum(w[i] * states[i][k] for i in range(len(SITES))) for k in states[0]}
        gmodel.load_state_dict(avg)                   # plain sample-weighted FedAvg
    return gmodel, rows


def calibration_scores(model, data):
    """Log-loss and AUC on the pooled PUBLIC calibration records (49 in total)."""
    X = torch.cat([data[s]["calib"][0] for s in SITES])
    y = torch.cat([data[s]["calib"][1] for s in SITES])
    with torch.no_grad():
        logits = model(X).squeeze(1)
        loss = float(LOSS(logits, y))
    auc = roc_auc_score(y.numpy(), logits.numpy()) if 0 < y.sum() < len(y) else np.nan
    return loss, auc


def part1_lr_pilot(data, d, seeds):
    rows = []
    for lr in LR_GRID:
        for cond in ("clip_only", "eps4"):
            for seed in seeds:
                t0 = time.time()
                model, _ = train_dp_fedavg(CONDITIONS[cond], seed, lr, data, d)
                loss, auc = calibration_scores(model, data)
                rows.append({"lr": lr, "condition": cond, "seed": seed,
                             "calib_logloss": loss, "calib_auc": auc})
                print(f"lr {lr} {cond} seed {seed} ({time.time() - t0:.1f} s)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "lr_pilot.csv", index=False)
    print("\n=== PART 1: learning-rate pilot (public calibration data only) ===")
    print("Lower log-loss is better; higher AUC is better. Mean and std over pilot seeds.")
    t = df.groupby(["condition", "lr"])[["calib_logloss", "calib_auc"]].agg(["mean", "std"]).round(3)
    print(t.to_string())
    print("\nHow to choose: take the lr with the lowest mean log-loss under eps4. If another"
          "\nlr is within one std of it, prefer the one that also works for clip_only."
          "\nWrite the choice and the date in your protocol log BEFORE the main runs.")
    return df


def summarize(diag):
    """Mean cosine per condition / reference / hospital, plus the DP x reference contrast."""
    d = diag[diag["round"] > WARMUP]
    per_seed = (d.groupby(["condition", "ref", "site", "seed"])
                  .agg(cosine=("cosine", "mean"),
                       zero_trust=("cosine", lambda x: float((x <= 0).mean())),
                       norm_ratio=("norm_ratio", "mean")).reset_index())
    summ = (per_seed.groupby(["condition", "ref", "site"])
                    .agg(cos_mean=("cosine", "mean"), cos_sd=("cosine", "std"),
                         share_of_rounds_zero_trust=("zero_trust", "mean"),
                         norm_ratio=("norm_ratio", "mean")).round(3).reset_index())
    return per_seed, summ


def part2_trust_diag(data, d, seeds):
    refs = {name: load_reference(name) for name in REFS}
    for name, (X, y, sites) in refs.items():
        print(f"{name}: {len(y)} records, hospitals {pd.Series(sites).value_counts().to_dict()}, "
              f"positive share {float(y.mean()):.2f}")
    all_rows = []
    for cond, eps in CONDITIONS.items():
        for seed in seeds:
            t0 = time.time()
            _, rows = train_dp_fedavg(eps, seed, DIAG_LR, data, d, refs=refs)
            for r in rows:
                r["condition"] = cond
            all_rows += rows
            print(f"done {cond} seed {seed} ({time.time() - t0:.1f} s)", flush=True)
    diag = pd.DataFrame(all_rows)
    diag.to_csv(OUT / "trust_diag_rounds.csv", index=False)
    per_seed, summ = summarize(diag)
    summ.to_csv(OUT / "trust_diag_summary.csv", index=False)

    print(f"\n=== PART 2: trust diagnostic (rounds {WARMUP + 1}-{ROUNDS}, lr {DIAG_LR}) ===")
    print("Mean cosine score per hospital (1 = same direction, <= 0 = zero trust):")
    for ref in REFS:
        print(f"\nReference set {ref}")
        print(summ[summ.ref == ref].pivot(index="condition", columns="site", values="cos_mean")
              [SITES].round(3).to_string())
    print("\nShare of rounds with zero trust (cosine <= 0), reference R1_balanced:")
    print(summ[summ.ref == "R1_balanced"].pivot(index="condition", columns="site",
          values="share_of_rounds_zero_trust")[SITES].round(3).to_string())

    # the main contrast of the project: does noise make the reference bias worse?
    p = per_seed.pivot_table(index=["seed", "site"], columns=["condition", "ref"], values="cosine")
    print("\nInteraction on mean cosine, by hospital (paired over seeds):")
    print("  [DP(R3) - DP(R1)] - [clip_only(R3) - clip_only(R1)]; negative = noise makes")
    print("  the skewed reference hurt this hospital more.")
    for dp_cond in ("eps8", "eps4"):
        eff = ((p[(dp_cond, "R3_skewed")] - p[(dp_cond, "R1_balanced")])
               - (p[("clip_only", "R3_skewed")] - p[("clip_only", "R1_balanced")]))
        out = eff.groupby("site").agg(["mean", "std"]).round(3).reindex(SITES)
        print(f"\n{dp_cond}:\n{out.to_string()}")
    return diag


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["lr", "diag"], default=None)
    ap.add_argument("--quick", action="store_true", help="2 seeds and 5 rounds, for a fast test")
    a = ap.parse_args()
    if a.quick:
        PILOT_SEEDS, FINAL_SEEDS, ROUNDS, WARMUP = PILOT_SEEDS[:2], FINAL_SEEDS[:2], 5, 1
        dp_pilot.ROUNDS = 5
    data, feats = load_heart()
    d = len(feats)
    if a.only in (None, "lr"):
        part1_lr_pilot(data, d, PILOT_SEEDS)
    if a.only in (None, "diag"):
        part2_trust_diag(data, d, FINAL_SEEDS)
    print("\nSaved to", OUT)