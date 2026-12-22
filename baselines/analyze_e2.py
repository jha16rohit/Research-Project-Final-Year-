# analyze_e2.py - apply the Gate 2 rule to the clean runs.
#   python -m baselines.analyze_e2            (main runs)
#   python -m baselines.analyze_e2 confirm    (or: trial)
import itertools
import sys
import numpy as np
import pandas as pd
from baselines.fl_common import ROOT

# Fix these with your supervisor BEFORE the main runs
MARGIN, NO_EFFECT, PRIMARY_SICK, N_BOOT = 0.10, 0.05, 16, 10000


def contrasts(t, col, dp, sick):
    """One value per reference draw (rounds are already averaged; seeds averaged here)."""
    p = t[t.sick == sick].pivot_table(index="draw", columns=["dp", "mix"], values=col)
    rise = p[(dp, "R3")] - p[("clip", "R3")]
    inter = rise - (p[(dp, "R1")] - p[("clip", "R1")])
    return rise.dropna().to_numpy(), inter.dropna().to_numpy()


def interval(x):
    rng = np.random.default_rng(1)
    m = rng.choice(x, (N_BOOT, len(x))).mean(axis=1)
    return x.mean(), np.quantile(m, 0.025), np.quantile(m, 0.975)


def sign_flip_p(x):
    signs = np.array(list(itertools.product([-1, 1], repeat=len(x))))
    return float(np.mean(np.abs(signs @ x) >= abs(x.sum()) - 1e-12))


def holm(p):
    order = np.argsort(p)
    adj = np.maximum.accumulate((len(p) - np.arange(len(p))) * np.array(p)[order])
    out = np.empty(len(p))
    out[order] = np.minimum(adj, 1)
    return out


if __name__ == "__main__":
    tag = sys.argv[1] if len(sys.argv) > 1 else "main"
    t = pd.read_csv(ROOT / "data" / "results_v3" / f"e2_{tag}_runs.csv")
    t = t[(t.attack == "none") & (t["agg"] == "fltrust")]
    for dp in sorted(set(t.dp) - {"clip"}):
        for sick in sorted(t.sick.unique()):
            rise, inter = contrasts(t, "honest_frr", dp, sick)
            (r, rl, rh), (i, il, ih) = interval(rise), interval(inter)
            role = "PRIMARY" if sick == PRIMARY_SICK and dp == "eps4" else "secondary"
            print(f"\n{dp}, {sick}/24 sick ({role}), {len(rise)} draws")
            print(f"  noise rise on R3 : {r:+.3f} [{rl:+.3f}, {rh:+.3f}]")
            print(f"  interaction      : {i:+.3f} [{il:+.3f}, {ih:+.3f}]")
            if role == "PRIMARY":
                if r >= MARGIN and rl > 0 and il > 0:
                    verdict = "FAILURE"
                elif rh < NO_EFFECT:
                    verdict = "NO MEANINGFUL EFFECT"
                else:
                    verdict = "INCONCLUSIVE"
                print("  Gate 2:", verdict if tag != "trial" else "(trial run, ignore)")
        sites = ["cleveland", "hungary", "switzerland", "va"]
        xs = [contrasts(t, f"rej_{s}", dp, PRIMARY_SICK)[1] for s in sites]
        adj = holm([sign_flip_p(x) for x in xs])
        print(f"\n  Per hospital interaction, {dp} (secondary, Holm-adjusted p):")
        for s, x, p in zip(sites, xs, adj):
            print(f"    {s:12s} {x.mean():+.3f}  p={p:.3f}")