# trust_diagnostic_v2.py   (Step 1 of the failure finding)
# PURPOSE: Fix the four weak points of the first diagnostic, still using ordinary
# DP-FedAvg (the trust score is only OBSERVED, it does not change the training):
#   1. MANY reference draws (10) per reference condition, not one lucky draw.
#   2. LABEL-MATCHED reference sets (R2_matched, R3_matched): same hospital mix as
#      R2 / R3 but the same number of sick patients as R1.
#   3. TWO trust scores, each raw and smoothed over the last 10 rounds:
#        cos  = cosine between the hospital's update and the server's reference update
#        zeno = how much the hospital's update lowers the loss on the reference set
#      "Zero trust" means score <= 0.
#   4. ATTACK A1: Hungary flips all its training labels from round 1 (it still follows
#      the same DP pipeline; confirm this assumption with your supervisor).
#      We then check how well each score separates Hungary from the honest hospitals.
#
# Run from the project folder:
#   python -m baselines.trust_diagnostic_v2 --quick   (fast test: 2 seeds, 5 rounds, 2 draws)
#   python -m baselines.trust_diagnostic_v2           (full run)
# Output (only in data\results_v3):
#   reference_draws.csv, trust_diag2_by_draw.csv, trust_diag2_detection.csv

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
from baselines.fl_common import SITES, load_heart, reference_sets, make_model, train_local

# ---------- SETTINGS ----------
SEEDS = [11, 22, 33, 44, 55]
DIAG_LR = 0.01                          # chosen in the learning-rate pilot
CONDITIONS = {"clip_only": None, "eps8": 8.0, "eps4": 4.0}
ATTACKS = ["A0", "A1"]                  # A0 = all honest, A1 = Hungary flips its labels
ATTACKER = "hungary"
N_DRAWS, DRAW_SEED = 10, 201
WINDOW, WARMUP = 10, 10                 # smoothing window; rounds ignored at the start
RECALL = 0.80                           # malicious recall used to compare false rejections
SCORES = ["cos_raw", "cos_smooth", "zeno_raw", "zeno_smooth"]
ROUNDS, EPOCHS, BATCH = dp_pilot.ROUNDS, dp_pilot.EPOCHS, dp_pilot.BATCH

OUT = PROJECT_ROOT / "data" / "results_v3"
OUT.mkdir(parents=True, exist_ok=True)
LOSS = nn.BCEWithLogitsLoss()


def flat(state):
    return torch.cat([state[k].flatten() for k in sorted(state)])


def ref_loss(state, X, y):
    """Loss of the model given by 'state' on a reference set."""
    logits = X @ state["weight"].T + state["bias"]
    return float(LOSS(logits.squeeze(1), y))


def smooth(a, w):
    """Average of the last w rounds (axis 0), using fewer at the start."""
    c = np.cumsum(a, axis=0)
    out = np.empty_like(a)
    for r in range(a.shape[0]):
        lo = max(0, r - w + 1)
        out[r] = (c[r] - (c[lo - 1] if lo > 0 else 0)) / (r - lo + 1)
    return out


def run_one(eps, seed, attack, data, d, refs):
    """One DP-FedAvg training run. Returns {score name: array (rounds, ref, draw, site)}."""
    dp_pilot.LR = DIAG_LR
    train = {s: data[s]["train"] for s in SITES}
    if attack == "A1":
        X, y = train[ATTACKER]
        train[ATTACKER] = (X, 1.0 - y)                       # label flip
    clients = {s: DPClient(*train[s], d, eps, seed * 10 + i) for i, s in enumerate(SITES)}
    gmodel = make_model(d, seed)
    sizes = np.array([len(data[s]["train"][0]) for s in SITES], dtype=float)
    w = sizes / sizes.sum()
    names = list(refs)
    nd = len(refs[names[0]])
    cos = np.zeros((ROUNDS, len(names), nd, len(SITES)))
    zen = np.zeros_like(cos)
    for r in range(ROUNDS):
        g_state = {k: v.clone() for k, v in gmodel.state_dict().items()}
        g_flat = flat(g_state)
        states = [clients[s].train_round(g_state) for s in SITES]
        deltas = [flat(st) - g_flat for st in states]
        for a, name in enumerate(names):
            for b, (Xr, yr, _) in enumerate(refs[name]):
                m = copy.deepcopy(gmodel)                    # server's own update, public data only
                train_local(m, Xr, yr, EPOCHS, DIAG_LR, BATCH, seed * 1000 + r)
                rd = flat(m.state_dict()) - g_flat
                base = ref_loss(g_state, Xr, yr)
                for i in range(len(SITES)):
                    cos[r, a, b, i] = float(torch.dot(deltas[i], rd) / (deltas[i].norm() * rd.norm() + 1e-12))
                    zen[r, a, b, i] = base - ref_loss(states[i], Xr, yr)
        avg = {k: sum(w[i] * states[i][k] for i in range(len(SITES))) for k in states[0]}
        gmodel.load_state_dict(avg)                          # plain sample-weighted FedAvg
    return {"cos_raw": cos, "cos_smooth": smooth(cos, WINDOW),
            "zeno_raw": zen, "zeno_smooth": smooth(zen, WINDOW)}


def by_draw_rows(arrs, cond, attack, seed, names):
    rows = []
    sl = slice(WARMUP, None)
    for a, name in enumerate(names):
        for b in range(arrs["cos_raw"].shape[2]):
            for i, s in enumerate(SITES):
                row = {"condition": cond, "attack": attack, "seed": seed,
                       "ref": name, "draw": b, "site": s}
                for sc in SCORES:
                    v = arrs[sc][sl, a, b, i]
                    row[f"{sc}_mean"] = float(v.mean())
                    row[f"{sc}_zero"] = float((v <= 0).mean())   # share of rounds with zero trust
                rows.append(row)
    return rows


def detection_rows(arrs, cond, seed, names):
    """Attack run: how well does each score separate the attacker from honest hospitals?"""
    rows, sl = [], slice(WARMUP, None)
    mi = SITES.index(ATTACKER)
    hi = [i for i in range(len(SITES)) if i != mi]
    for a, name in enumerate(names):
        for sc in SCORES:
            mal = arrs[sc][sl, a, :, mi].ravel()
            hon = arrs[sc][sl, a, :, :][..., hi].ravel()
            labels = np.r_[np.ones(len(mal)), np.zeros(len(hon))]
            auc = roc_auc_score(labels, -np.r_[mal, hon])        # low score = suspicious
            thr = np.quantile(mal, RECALL)                       # reject if score <= thr
            rows.append({"condition": cond, "seed": seed, "ref": name, "score": sc,
                         "sep_auc": auc, "recall": float((mal <= thr).mean()),
                         "honest_frr": float((hon <= thr).mean())})
    return rows


def report(bd, det, refs):
    ref_order = list(refs)
    cond_order = list(CONDITIONS)
    print("\n=== Reference sets (per draw) ===")
    for name in ref_order:
        pos = [int(y.sum()) for _, y, _ in refs[name]]
        counts = pd.Series(refs[name][0][2]).value_counts().reindex(SITES).fillna(0).astype(int).to_dict()
        print(f"{name:16s} sick patients per draw: mean {np.mean(pos):.1f} (min {min(pos)}, max {max(pos)}) | hospital mix {counts}")

    a0 = bd[bd.attack == "A0"]
    for sc in ("cos_smooth", "zeno_smooth"):
        print(f"\n=== A0 (no attack): share of rounds with ZERO trust, score {sc} ===")
        print("(honest hospitals; this is the false-rejection rate of that score)")
        t = (a0.groupby(["ref", "condition", "site"])[f"{sc}_zero"].mean().unstack("site")[SITES]
               .reindex(pd.MultiIndex.from_product([ref_order, cond_order])).round(2))
        print(t.to_string())

    print("\n=== Does noise make a biased reference worse?  (A0, mean score, paired over seeds) ===")
    print("contrast = [DP(ref) - DP(R1)] - [clip_only(ref) - clip_only(R1)]. Negative = worse for that hospital.")
    print("If R3_matched shows much less than R3_skewed, the effect came from the sick-patient share, not the mix.")
    for sc in ("cos_smooth", "zeno_smooth"):
        p = a0.groupby(["seed", "site", "condition", "ref"])[f"{sc}_mean"].mean().unstack(["condition", "ref"])
        for eps in ("eps8", "eps4"):
            for ref in ("R3_skewed", "R3_matched", "R2_proportional", "R2_matched"):
                eff = ((p[(eps, ref)] - p[(eps, "R1_balanced")])
                       - (p[("clip_only", ref)] - p[("clip_only", "R1_balanced")]))
                g = eff.groupby("site").agg(["mean", "std"]).reindex(SITES).round(3)
                print(f"\n{sc} | {eps} | {ref}:  " + "  ".join(f"{s} {g.loc[s,'mean']:+.3f} (sd {g.loc[s,'std']:.3f})" for s in SITES))

    print("\n=== A1 (Hungary attacks): can the score tell Hungary apart? ===")
    print("sep_auc: 1.0 = perfect, 0.5 = cannot tell.  FRR: honest rejections when 80% of attacker rounds are caught.")
    for col, title in (("sep_auc", "separation AUC"), ("honest_frr", "honest false rejection at 80% recall")):
        t = (det.groupby(["ref", "condition", "score"])[col].mean().unstack("score")[SCORES]
                .reindex(pd.MultiIndex.from_product([ref_order, cond_order])).round(2))
        print(f"\n{title}:\n{t.to_string()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    if a.quick:
        SEEDS, ROUNDS, N_DRAWS, WINDOW, WARMUP = SEEDS[:2], 5, 2, 3, 1
        dp_pilot.ROUNDS = 5
    data, feats = load_heart()
    d = len(feats)
    refs, manifest = reference_sets(N_DRAWS, DRAW_SEED)
    manifest.to_csv(OUT / "reference_draws.csv", index=False)
    names = list(refs)
    bd_rows, det_rows = [], []
    for attack in ATTACKS:
        for cond, eps in CONDITIONS.items():
            for seed in SEEDS:
                t0 = time.time()
                arrs = run_one(eps, seed, attack, data, d, refs)
                bd_rows += by_draw_rows(arrs, cond, attack, seed, names)
                if attack == "A1":
                    det_rows += detection_rows(arrs, cond, seed, names)
                print(f"done {attack} {cond} seed {seed} ({time.time() - t0:.1f} s)", flush=True)
    bd, det = pd.DataFrame(bd_rows), pd.DataFrame(det_rows)
    bd.to_csv(OUT / "trust_diag2_by_draw.csv", index=False)
    det.to_csv(OUT / "trust_diag2_detection.csv", index=False)
    report(bd, det, refs)
    print("\nSaved to", OUT)