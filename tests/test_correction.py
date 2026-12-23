"""Synthetic sanity check. These numbers are NOT research results."""
import numpy as np

from baselines import aggregators as A
from baselines.Failure_Correction.correction import (
    VARIANTS, Smoother, aggregate, aggregate_result, cosine_scores,
    fit_calibration, rejection_metrics, zeno_scores,
)


SIGMA = {"clip": np.zeros(4), "eps4": np.array([2.11, 2.28, 4.87, 3.06])}
BIAS = np.array([0.5, -0.1, 0.7, 0.4])          # Hungary disagrees with the reference


def make_run(rng, sigma, attacker=None, rounds=50):
    s = BIAS + rng.normal(0, 1, (rounds, 4)) * (0.08 + 0.04 * sigma)
    if attacker is not None:
        s[:, attacker] *= -1                     # sign reversal flips the cosine
    return s



def main():
    rng = np.random.default_rng(0)

    # Independent, attack-free calibration runs
    clean = [
        (make_run(rng, sigma), sigma)
        for sigma in SIGMA.values()
        for _ in range(5)
    ]

    # Identical held-out inputs for every configuration
    eval_rng = np.random.default_rng(2026)
    sigma = SIGMA["eps4"]

    clean_eval = [
        make_run(eval_rng, sigma)
        for _ in range(5)
    ]

    attacked_eval = {
        attacker: [
            make_run(eval_rng, sigma, attacker)
            for _ in range(5)
        ]
        for attacker in range(4)
    }

    sites = [
        "Cleveland",
        "Hungary",
        "Switzerland",
        "VA",
    ]

    def evaluate(scores, cal, beta):
        sm = Smoother(beta) if beta is not None else None
        threshold = cal.threshold(sigma)

        return np.array([
            (sm(row) if sm else row) <= threshold
            for row in scores
        ])

    for beta in (None, 0.8):
        for variant in VARIANTS:

            cal = fit_calibration(
                clean,
                variant,
                target_frr=0.05,
                beta=beta,
            )

            clean_frr = []
            attacked_frr = []
            main_frr = []
            recalls = []
            site_recalls = {}

            for scores in clean_eval:
                rejected = evaluate(scores, cal, beta)
                clean_frr.append(
                    rejection_metrics(rejected)["frr_all_sites"]
                )

            for attacker, runs in attacked_eval.items():
                current_recalls = []

                for scores in runs:
                    rejected = evaluate(scores, cal, beta)

                    metrics = rejection_metrics(
                        rejected,
                        attacker,
                    )

                    attacked_frr.append(
                        metrics["frr_all_sites"]
                    )
                    main_frr.append(
                        metrics["frr_main_sites"]
                    )
                    recalls.append(
                        metrics["malicious_recall"]
                    )
                    current_recalls.append(
                        metrics["malicious_recall"]
                    )

                site_recalls[sites[attacker]] = np.mean(
                    current_recalls
                )

            print(
                f"\n{variant.upper()} "
                f"| smoothing={beta is not None}"
            )
            print(f"Clean FRR:    {np.mean(clean_frr):.3f}")
            print(f"Attacked FRR: {np.mean(attacked_frr):.3f}")
            print(f"Main FRR:     {np.mean(main_frr):.3f}")
            print(f"Recall:       {np.mean(recalls):.3f}")

            for site, recall in site_recalls.items():
                print(f"  {site:12s}: {recall:.3f}")

    # FLTrust aggregation checks
    ref = np.array([1.0, 0.0])

    ups = np.array([
        [2.0, 0.0],
        [1.0, 1.0],
        [-3.0, 0.0],
        [0.5, 0.0],
    ])

    scores = cosine_scores(ups, ref)

    g, rej = aggregate(
        ups, scores, np.zeros(4), ref, "fltrust"
    )

    assert rej.tolist() == [False, False, True, False]
    assert g[0] > 0

    # Genuine Zeno loss-based scoring check
    w = np.zeros(2)

    def ref_loss(weights):
        return np.sum((weights - ref) ** 2)

    z_updates = np.array([
        [0.5, 0.0],
        [0.8, 0.0],
        [-1.0, 0.0],
        [0.2, 0.0],
    ])

    z_scores = zeno_scores(w, z_updates, ref_loss)

    g, rej = aggregate(
        z_updates,
        z_scores,
        np.zeros(4),
        mode="zeno",
    )

    assert rej.tolist() == [False, False, True, False]
    assert g[0] > 0

    # All-rejected edge case
    g, rej = aggregate(
        ups, scores, np.full(4, 2.0), ref
    )

    assert rej.all()
    assert not g.any()

    print("\nAll synthetic aggregation checks passed.")
    regression_checks()


def regression_checks():
    count = 0
    def check(condition, label):
        nonlocal count
        assert condition, label
        count += 1
        print(f"PASS: {label}")

    d = np.array([[2., 0.], [0., 3.], [-1., 0.], [1., 1.]])
    r = np.array([1., 0.])
    d0, r0 = d.copy(), r.copy()
    scores = cosine_scores(d, r)
    baseline = A.fltrust(d, r)
    candidate = aggregate_result(d, scores, 0., r)
    check(np.allclose(candidate.delta, baseline.delta), "FLTrust baseline delta parity")
    check(np.allclose(candidate.weights, baseline.weights), "FLTrust baseline weight parity")
    check(np.array_equal(candidate.rejected, A.rejected(candidate.weights)),
          "rejection mask equals effective zero weights")
    check(np.array_equal(d, d0) and np.array_equal(r, r0), "no input mutation")

    zero = aggregate_result(d, np.ones(4), -1., np.zeros(2))
    check(zero.flags["root_zero_norm"] and zero.rejected.all()
          and not zero.delta.any() and not zero.weights.any(), "zero root -> all rejected and no-op")
    bad_root = aggregate_result(d, np.ones(4), -1., [np.nan, 0.])
    check(bad_root.flags["root_nonfinite"] and bad_root.rejected.all(), "nonfinite root -> no-op")

    z = np.array([[0., 0.], [1., 0.], [np.nan, 1.], [np.inf, 2.]])
    result = aggregate_result(z, np.ones(4), -.1, r)
    check(result.rejected.tolist() == [True, False, True, True],
          "zero/nonfinite current updates rejected even with positive smoothed scores")
    check(np.allclose(result.weights, [0., 1., 0., 0.])
          and np.allclose(result.delta, [1., 0.]), "no dilution or zero-times-NaN")
    tiny = aggregate_result(d[:2], [1., 1e-13], 0., r)
    check(tiny.rejected.tolist() == [False, True] and np.allclose(tiny.weights, [1., 0.]),
          "negligible weights excluded and renormalized")
    none = aggregate_result(d, np.zeros(4), 0., r)
    check(none.rejected.all() and none.flags["no_update"] and not none.delta.any(),
          "all rejected -> no-op")
    check(not np.isfinite(cosine_scores(z, r)[2:]).any(), "invalid raw cosine rows are NaN")

    # Compare the real E2 norm penalty and explicit learning rate.
    g = np.array([.1, -.2])
    updates = np.array([[.03, .04], [-.07, .02], [.1, -.04], [0., 0.]])
    loss = lambda w: float(np.sum((np.asarray(w) - 1.) ** 2))
    ref_zeno = A.zeno(updates, loss, g, b=1, rho=5e-5, lr=.01)
    zeno = zeno_scores(g, updates, loss, rho=5e-5, lr=.01)
    check(np.allclose(zeno, ref_zeno.flags["scores"]), "Zeno E2 score parity")
    check(np.allclose(zeno_scores(g, updates, loss), zeno),
          "Zeno default parameters match E2")
    ref_zeno2 = A.zeno(updates, loss, g, b=1, rho=.01, lr=.03)
    check(np.allclose(zeno_scores(g, updates, loss, rho=.01, lr=.03),
                      ref_zeno2.flags["scores"]), "Zeno nondefault rho/LR parity")
    threshold_zeno = aggregate_result(updates, zeno, 1e6, mode="zeno")
    check(threshold_zeno.rejected.all() and not threshold_zeno.delta.any()
          and np.sum(A.rejected(ref_zeno.weights)) == 1,
          "threshold-Zeno distinct from original fixed-b=1")

    sm = Smoother(.8)
    sm([1., 2.])
    b = sm([np.nan, 4.])
    c = sm([3., 4.])
    check(np.isnan(b[0]) and np.allclose(c, [1.4, 2.72]),
          "EMA nonfinite observation does not poison state")
    check(np.allclose(Smoother(.8)([3., 4.]), [3., 4.]), "new-run EMA starts fresh")

    def raises(fn, name):
        try:
            fn()
        except ValueError:
            check(True, name)
        else:
            raise AssertionError(name)
    raises(lambda: aggregate_result(d, scores, 0., mode="bad"), "unknown mode rejected")
    raises(lambda: aggregate_result(d, scores, np.nan, r), "nonfinite threshold rejected")
    raises(lambda: zeno_scores(g, updates, loss, lr=0), "invalid LR rejected")
    raises(lambda: fit_calibration([], "both"), "empty calibration rejected")
    raises(lambda: fit_calibration([(np.ones((20, 4)), np.zeros(4))], "both"),
           "no sigma variation rejected for noise-aware fit")
    raises(lambda: fit_calibration([(np.ones((20, 4)), [-1, 0, 0, 0])], "reference"),
           "negative sigma rejected")
    raises(lambda: fit_calibration([(np.full((20, 4), np.nan), np.zeros(4))], "reference"),
           "nonfinite calibration rejected")

    rr = rejection_metrics([[0, 1, 1, 0], [1, 1, 1, 0]], attacker=1)
    check(np.isclose(rr["frr_all_sites"], .5) and np.isclose(rr["frr_main_sites"], .25)
          and rr["malicious_recall"] == 1., "all/main honest FRR and malicious recall")
    print(f"\n{count} correction regression checks passed.")


if __name__ == "__main__":
    main()
