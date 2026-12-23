# dp_pilot.py
# PURPOSE: Tasks T11 and T12 - add privacy (DP-SGD) to federated training and check
# that it is FEASIBLE on our small hospitals before we build the real experiments.
#
# Three conditions, each with 5 seeds, all using FedAvg on logistic regression:
#   clip_only = gradients are clipped (C = 1.0) but NO noise is added
#   eps8      = clipping + noise calibrated so each hospital spends epsilon = 8
#   eps4      = clipping + noise calibrated so each hospital spends epsilon = 4
# (delta = 1e-5 everywhere. Privacy is per RECORD, inside each hospital.)
#
# What we look at:
#   - the noise multiplier (sigma) each hospital needs. Bigger = noisier.
#     Switzerland has only 21 training records, so it needs the most noise.
#   - the epsilon actually spent (must not go above the target)
#   - whether the DP model still beats the trivial "predict everyone is sick" model
#
# Install once (inside your .venv):  pip install opacus
# Run from FINAL YEAR:  python -m baselines.dp_pilot
# Output: data\results_v3\dp_pilot_summary.csv  and  dp_pilot_per_site.csv

import sys
import time
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import f1_score
from opacus import PrivacyEngine

warnings.filterwarnings("ignore", category=UserWarning)   # hide harmless Opacus notices

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from baselines.fl_common import SITES, load_heart, make_model, evaluate

# ---------- SETTINGS (all from the plan) ----------
SEEDS = [11, 22, 33, 44, 55]
ROUNDS, EPOCHS, LR, BATCH = 50, 1, 0.01, 8
CLIP = 1.0                         # per-record gradient clipping norm C
DELTA = 1e-5
CONDITIONS = {"clip_only": None, "eps8": 8.0, "eps4": 4.0}   # name -> target epsilon

OUT = PROJECT_ROOT / "data" / "results_v3"   # only the results go in this new folder
OUT.mkdir(parents=True, exist_ok=True)
LOSS = nn.BCEWithLogitsLoss()


class DPClient:
    """One hospital. It owns a private model and a privacy accountant that keeps
    counting across all 50 rounds, so the total privacy cost stays honest."""

    def __init__(self, X, y, n_features, target_epsilon, seed):
        torch.manual_seed(seed)
        model = nn.Linear(n_features, 1)
        opt = torch.optim.SGD(model.parameters(), lr=LR)
        loader = DataLoader(TensorDataset(X, y), batch_size=BATCH, shuffle=True,
                            generator=torch.Generator().manual_seed(seed))
        noise_gen = torch.Generator().manual_seed(seed + 7)       # makes the noise repeatable
        self.engine = PrivacyEngine(accountant="rdp")
        self.target_epsilon = target_epsilon
        if target_epsilon is None:
            # clip only: noise multiplier 0, so nothing random is added
            self.model, self.opt, self.loader = self.engine.make_private(
                module=model, optimizer=opt, data_loader=loader,
                noise_multiplier=0.0, max_grad_norm=CLIP,
                poisson_sampling=True, noise_generator=noise_gen)
        else:
            # Opacus picks the noise level so that ROUNDS*EPOCHS passes cost target_epsilon
            self.model, self.opt, self.loader = self.engine.make_private_with_epsilon(
                module=model, optimizer=opt, data_loader=loader,
                target_epsilon=target_epsilon, target_delta=DELTA,
                epochs=ROUNDS * EPOCHS, max_grad_norm=CLIP,
                poisson_sampling=True, noise_generator=noise_gen)
        self.sigma = float(self.opt.noise_multiplier)

    def train_round(self, global_state):
        """Start from the global model, train one epoch with clipping + noise,
        and return the new weights (this is what leaves the hospital)."""
        self.model._module.load_state_dict(global_state)
        self.model.train()
        for _ in range(EPOCHS):
            for xb, yb in self.loader:           # Opacus draws random (Poisson) batches
                self.opt.zero_grad()
                LOSS(self.model(xb).squeeze(1), yb).backward()
                self.opt.step()                   # clip each record, add noise, update
        return {k: v.detach().clone() for k, v in self.model._module.state_dict().items()}

    def epsilon_spent(self):
        return None if self.target_epsilon is None else float(self.engine.get_epsilon(DELTA))


def dp_fedavg(data, n_features, target_epsilon, seed):
    """Federated averaging where every hospital trains with DP-SGD."""
    clients = {s: DPClient(*data[s]["train"], n_features, target_epsilon, seed * 10 + i)
               for i, s in enumerate(SITES)}
    global_model = make_model(n_features, seed)
    sizes = np.array([len(data[s]["train"][0]) for s in SITES], dtype=float)
    w = sizes / sizes.sum()                       # bigger hospital counts more
    for _ in range(ROUNDS):
        states = [clients[s].train_round(global_model.state_dict()) for s in SITES]
        avg = {k: sum(w[i] * states[i][k] for i in range(len(SITES))) for k in states[0]}
        global_model.load_state_dict(avg)
    return global_model, clients


def all_positive_f1(data):
    """Score of the lazy model that says 'everyone is sick' on each hospital's test set."""
    out = {}
    for s in SITES:
        y = data[s]["test"][1].numpy().astype(int)
        out[s] = f1_score(y, np.ones_like(y), zero_division=0)
    return out


if __name__ == "__main__":
    data, feats = load_heart()
    d = len(feats)
    lazy = all_positive_f1(data)
    summary_rows, site_rows = [], []

    for cond, eps in CONDITIONS.items():
        for seed in SEEDS:
            t0 = time.time()
            model, clients = dp_fedavg(data, d, eps, seed)
            per_site, summ = evaluate(lambda s: model, data)
            row = {"run_id": f"T11-{cond}-{seed}", "experiment": "T11", "method": cond,
                   "model": "logreg", "dp": "off" if cond == "clip_only" else "on",
                   "target_epsilon": eps, "seed": seed, **summ,
                   "runtime_s": round(time.time() - t0, 1)}
            for s in SITES:
                row[f"sigma_{s}"] = round(clients[s].sigma, 3)
                e = clients[s].epsilon_spent()
                row[f"eps_spent_{s}"] = None if e is None else round(e, 3)
            summary_rows.append(row)
            for s, m in per_site.items():
                site_rows.append({"method": cond, "seed": seed, "site": s, **m})
            print(f"done {cond} seed {seed}  ({row['runtime_s']} s)", flush=True)

    summary = pd.DataFrame(summary_rows)
    sites = pd.DataFrame(site_rows)
    summary.to_csv(OUT / "dp_pilot_summary.csv", index=False)
    sites.to_csv(OUT / "dp_pilot_per_site.csv", index=False)

    # ---------- printed report ----------
    print("\n1) Noise multiplier each hospital needs (bigger = noisier):")
    print(summary.groupby("method")[[f"sigma_{s}" for s in SITES]].mean().round(2).to_string())
    print("\n2) Epsilon actually spent (must be at or below the target):")
    print(summary[summary.dp == "on"].groupby("method")[[f"eps_spent_{s}" for s in SITES]].max().round(2).to_string())
    cols = ["worst_site_f1", "mean_f1", "worst_site_auc", "pooled_auc"]
    print("\n3) Utility (mean and std over 5 seeds):")
    print(summary.groupby("method")[cols].agg(["mean", "std"]).round(3).to_string())
    print("\n4) F1 per hospital (mean over seeds):")
    print(sites.pivot_table(index="method", columns="site", values="f1").round(3).to_string())
    print("   'Everyone is sick' lazy model F1:",
          {s: round(v, 3) for s, v in lazy.items()})
    e1 = OUT / "e1_summary.csv"
    if e1.exists():
        base = pd.read_csv(e1)
        print("\n5) No-privacy FedAvg from E1 for comparison:")
        print(base[base.method == "fedavg"][cols].mean().round(3).to_string())
    print("\nSaved to", OUT)