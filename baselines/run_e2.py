# run_e2.py - E2: privacy x reference site mix x reference sick share, with optional attacks.
#   python -m baselines.run_e2 --check               build reference sets only, no training
#   python -m baselines.run_e2 --trial               small test (seed 11, 2 draws)
#   python -m baselines.run_e2                       clean runs (no attacker): used for Gate 2
#   python -m baselines.run_e2 --attacks A1 A2       attack runs: used for malicious recall
#   add --confirm for seeds 101-105 with fresh reference draws
#   add --eps 1 2 for the stress levels (clip-only is always the comparison)
# Results are saved after every run; running the same command again skips finished runs.
# FLTrust uses its own rule each round (cosine <= 0 means weight 0), NOT zeno_smooth.
import argparse
import json
import time
import warnings
import numpy as np
import pandas as pd
import torch

from baselines import dp_pilot, aggregators as A
from baselines.attacks import label_flip, sign_reverse
from baselines.dp_pilot import DPClient
from baselines.fl_common import ROOT, PROC, SITES, load_heart, make_model, train_local, evaluate

warnings.filterwarnings("ignore", category=UserWarning)

ROUNDS, EPOCHS, LR, BATCH = 50, 1, 0.01, 8
MIXES = {"R1": (6, 6, 6, 6), "R3": (18, 2, 2, 2)}     # cleveland, hungary, switzerland, va
SICK = [11, 13, 16]                                    # sick patients out of 24
OUT = ROOT / "data" / "results_v3"


def reference_draws(n_draws, seed):
    """Exact site mix AND exact number of sick patients, random within each hospital."""
    df = pd.read_csv(PROC / "heart_ready.csv")
    with open(PROC / "scaler_stats.json", encoding="utf-8") as f:
        feats = json.load(f)["features"]
    pool = df[df.split == "reference_pool"]
    rows = {s: {c: pool[(pool.site == s) & (pool.y == c)].index.to_numpy() for c in (0, 1)}
            for s in SITES}
    refs = {}
    for mix, counts in MIXES.items():
        low = [max(0, n - len(rows[s][0])) for s, n in zip(SITES, counts)]
        high = [min(n, len(rows[s][1])) for s, n in zip(SITES, counts)]
        for sick in SICK:
            if not sum(low) <= sick <= sum(high):
                raise ValueError(f"{mix} cannot have {sick} sick: range {sum(low)}-{sum(high)}")
            for draw in range(n_draws):
                rng = np.random.default_rng([seed, counts[0], sick, draw])
                k = list(low)
                while sum(k) < sick:
                    room = np.array(high, dtype=float) - k
                    k[rng.choice(4, p=room / room.sum())] += 1
                idx = np.concatenate([np.r_[rng.choice(rows[s][1], k[i], replace=False),
                                            rng.choice(rows[s][0], counts[i] - k[i], replace=False)]
                                      for i, s in enumerate(SITES)])
                part = df.loc[idx]
                refs[(mix, sick, draw)] = (
                    torch.tensor(part[feats].values, dtype=torch.float32),
                    torch.tensor(part["y"].values, dtype=torch.float32))
    return refs


def flat(state):
    return torch.cat([state["weight"].flatten(), state["bias"]]).numpy().astype(np.float64)


def unflat(v):
    v = torch.tensor(v, dtype=torch.float32)
    return {"weight": v[:-1].reshape(1, -1), "bias": v[-1:]}


def run_one(data, d, eps, seed, ref, agg, attack, attacker):
    dp_pilot.LR, dp_pilot.BATCH, dp_pilot.ROUNDS = LR, BATCH, ROUNDS
    train = {s: data[s]["train"] for s in SITES}
    if attack == "A1":
        X, y = train[attacker]
        train[attacker] = (X, label_flip(y))
    clients = {s: DPClient(*train[s], d, eps, seed * 10 + i) for i, s in enumerate(SITES)}
    model = make_model(d, seed)
    counts = np.array([len(data[s]["train"][0]) for s in SITES], dtype=float)
    Xr, yr = ref
    X64, y64 = Xr.numpy().astype(np.float64), yr.numpy().astype(np.float64)

    def ref_loss(p):
        z = X64 @ p[:-1] + p[-1]
        return float(np.mean(np.logaddexp(0.0, z) - y64 * z))

    weights = []
    for r in range(ROUNDS):
        state = {k: v.clone() for k, v in model.state_dict().items()}
        g = flat(state)
        deltas = np.stack([flat(clients[s].train_round(state)) - g for s in SITES])
        if attack == "A2":
            deltas = sign_reverse(deltas, SITES.index(attacker))
        if agg == "fltrust":
            root = make_model(d, seed)
            root.load_state_dict(state)
            train_local(root, Xr, yr, EPOCHS, LR, BATCH, seed * 1000 + r)
            res = A.fltrust(deltas, flat(root.state_dict()) - g)
        elif agg == "zeno_b1":
            res = A.zeno(deltas, ref_loss, g, b=1, lr=LR)
        elif agg == "median":
            res = A.coord_median(deltas)
        else:
            res = A.fedavg(deltas, counts)
        if res.weights is not None:
            weights.append(res.weights)
        model.load_state_dict(unflat(g + res.delta))
    return model, (np.array(weights) if weights else None), counts


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--trial", action="store_true")
    ap.add_argument("--confirm", action="store_true")
    ap.add_argument("--agg", default="fltrust", choices=["fltrust", "zeno_b1", "median", "fedavg"])
    ap.add_argument("--attacks", nargs="+", choices=["A1", "A2"])
    ap.add_argument("--eps", nargs="+", type=float, default=[4.0])
    a = ap.parse_args()

    seeds, draw_seed, tag = [11, 22, 33, 44, 55], 301, "main"
    if a.confirm:
        seeds, draw_seed, tag = [101, 102, 103, 104, 105], 401, "confirm"
    n_draws, shares = 10, SICK
    if a.attacks:                                       # smaller grid for attack runs
        n_draws, shares = 3, [16]
    if a.trial:
        seeds, tag = [11], "trial"
        n_draws = 2

    refs = reference_draws(n_draws, draw_seed)
    if a.check:
        for mix in MIXES:
            for sick in SICK:
                got = [int(refs[(mix, sick, i)][1].sum()) for i in range(n_draws)]
                print(mix, "asked", sick, "got", got)
        raise SystemExit

    cases = [("none", "none")] if not a.attacks else [(k, s) for k in a.attacks for s in SITES]
    grid = [(eps, mix, sick, draw, seed, atk, who)
            for atk, who in cases for eps in [None] + a.eps for mix in MIXES
            for sick in shares for draw in range(n_draws) for seed in seeds]
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"e2_{tag}_runs.csv"
    done = set(pd.read_csv(path).run_id) if path.exists() else set()
    data, feats = load_heart()
    print(f"{len(grid)} runs -> {path.name}")

    for n, (eps, mix, sick, draw, seed, atk, who) in enumerate(grid, 1):
        dp = "clip" if eps is None else f"eps{eps:g}"
        run_id = f"E2-{a.agg}-{atk}-{who}-{dp}-{mix}-s{sick}-d{draw}-{seed}"
        if run_id in done:
            continue
        t0 = time.time()
        model, W, counts = run_one(data, len(feats), eps, seed, refs[(mix, sick, draw)],
                                   a.agg, atk, who)
        _, summ = evaluate(lambda s: model, data)
        row = {"run_id": run_id, "agg": a.agg, "attack": atk, "attacker": who, "dp": dp,
               "mix": mix, "sick": sick, "draw": draw, "seed": seed, **summ}
        if W is not None:
            rej = A.rejected(W).mean(axis=0)
            att = np.array([A.attenuation(w, counts) for w in W]).mean(axis=0)
            for i, s in enumerate(SITES):
                row[f"rej_{s}"], row[f"att_{s}"] = rej[i], att[i]
            row["honest_frr"] = np.mean([rej[SITES.index(s)] for s in
                                         ("cleveland", "hungary", "va") if s != who])
            row["malicious_recall"] = rej[SITES.index(who)] if who != "none" else np.nan
        row["runtime_s"] = round(time.time() - t0, 1)
        pd.DataFrame([row]).to_csv(path, mode="a", header=not path.exists(), index=False)
        print(f"[{n}/{len(grid)}] {run_id} ({row['runtime_s']} s)", flush=True)