# analyze_t16.py   (Task T16) - per-hospital contrasts with 95% intervals. No training.
#   python -m baselines.analyze_t16            (main runs)
#   python -m baselines.analyze_t16 confirm    (or: trial)
# Seeds are averaged inside each reference draw; the interval resamples reference draws.
# Output: data\results_v3\t16_<tag>.csv
import sys
import pandas as pd
from baselines.analyze_e2 import interval, sign_flip_p, holm
from baselines.fl_common import ROOT, SITES


def per_draw(t, col):
    """Table: one row per reference draw, one column per (dp, mix, sick); seeds averaged."""
    return t.pivot_table(index="draw", columns=["dp", "mix", "sick"], values=col)


def row(table, site, label, x, p=None):
    x = x.dropna().to_numpy()
    mean, lo, hi = interval(x)
    return {"table": table, "site": site, "case": label, "mean": mean, "low": lo, "high": hi,
            "draws": len(x), "p_holm": p}


if __name__ == "__main__":
    tag = sys.argv[1] if len(sys.argv) > 1 else "main"
    t = pd.read_csv(ROOT / "data" / "results_v3" / f"e2_{tag}_runs.csv")
    t = t[t["agg"] == "fltrust"]
    clean, att = t[t.attack == "none"], t[t.attack != "none"]
    dps = sorted(set(clean.dp) - {"clip"})
    rows = []

    # 1) interaction for each hospital: [DP(R3)-DP(R1)] - [clip(R3)-clip(R1)]
    for dp in dps:
        for sick in sorted(clean.sick.unique()):
            xs = []
            for s in SITES:
                p = per_draw(clean, f"rej_{s}")
                xs.append((p[(dp, "R3", sick)] - p[(dp, "R1", sick)])
                          - (p[("clip", "R3", sick)] - p[("clip", "R1", sick)]))
            adj = holm([sign_flip_p(x.dropna().to_numpy()) for x in xs])
            rows += [row("1 interaction", s, f"{dp}, {sick} sick", x, a)
                     for s, x, a in zip(SITES, xs, adj)]

    # 2) sick share: rejection at the most sick minus rejection at the fewest
    low, high = clean.sick.min(), clean.sick.max()
    for s in SITES:
        p = per_draw(clean, f"rej_{s}")
        for dp in ["clip"] + dps:
            for mix in ("R1", "R3"):
                rows.append(row("2 sick share", s, f"{dp}, {mix}, {high} minus {low}",
                                p[(dp, mix, high)] - p[(dp, mix, low)]))

    # 3) malicious recall: DP minus clip-only (averaged over R1 and R3)
    for (atk, who), g in att.groupby(["attack", "attacker"]):
        p = g.pivot_table(index="draw", columns="dp", values="malicious_recall")
        for dp in dps:
            rows.append(row("3 recall change", who, f"{atk}, {dp} minus clip", p[dp] - p["clip"]))

    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "data" / "results_v3" / f"t16_{tag}.csv", index=False)
    for name, g in out.groupby("table"):
        g = g.drop(columns="table")
        if g.p_holm.isna().all():
            g = g.drop(columns="p_holm")
        print(f"\n=== {name} ===")
        print(g.to_string(index=False, float_format=lambda v: f"{v:+.3f}"))