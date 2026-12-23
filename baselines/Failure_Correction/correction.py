"""T18 correction primitives (NumPy only); no claim of end-to-end efficacy.

The legacy aggregate() tuple interface is preserved. Use aggregate_result()
in a new FL runner to log normalized effective weights, rejection and flags.
Keep baselines.aggregators.fltrust and .zeno(b=1) as separate baselines.

Threshold variants: original (zero), reference (site centre, pooled spread),
noise (pooled centre, sigma-dependent spread), both (site centre + sigma).
EMA is a separate, explicitly experimental switch (default beta=.8).
Fit on independent, attack-free calibration runs per score family and reference
design; use a separate development set for operating-point selection.
"""
from dataclasses import dataclass
import numpy as np

VARIANTS = ("original", "reference", "noise", "both")
NORM_EPS = 1e-12
WEIGHT_TOL = 1e-12  # same effective-rejection convention as aggregators.py
ZENO_RHO = 5e-5
E2_LR = 0.01


def _matrix(value, name):
    x = np.asarray(value, dtype=float)
    if x.ndim != 2 or not x.shape[0] or not x.shape[1]:
        raise ValueError(f"{name} must be a non-empty 2D matrix")
    return x


def _vector(value, n, name, *, scalar=False):
    x = np.asarray(value, dtype=float)
    if scalar and x.ndim == 0:
        x = np.full(n, float(x))
    if x.shape != (n,):
        raise ValueError(f"{name} must have shape ({n},)")
    return x


def _sigma(value, n):
    s = _vector(value, n, "sigma")
    if not np.isfinite(s).all() or (s < 0).any():
        raise ValueError("sigma must contain finite, nonnegative noise multipliers")
    return s


def _norms(updates):
    with np.errstate(over="ignore", invalid="ignore"):
        norms = np.linalg.norm(updates, axis=1)
    valid = np.isfinite(updates).all(axis=1) & np.isfinite(norms)
    return norms, valid


def cosine_scores(updates, ref_update):
    """Raw cosine, as in baseline FLTrust. Zero norm gives zero score.

    Nonfinite rows/root yield NaN. Aggregation MUST still validate the current
    update/root, since EMA or a negative threshold could accept a zero score.
    """
    d = _matrix(updates, "updates")
    r = _vector(ref_update, d.shape[1], "ref_update")
    out = np.zeros(len(d))
    norms, valid = _norms(d)
    out[~valid] = np.nan
    with np.errstate(over="ignore", invalid="ignore"):
        rn = np.linalg.norm(r)
    if not np.isfinite(r).all() or not np.isfinite(rn):
        return np.full(len(d), np.nan)
    if rn <= NORM_EPS:
        return out
    good = valid & (norms > NORM_EPS)
    if good.any():
        # Normalize before taking dot products to prevent unnecessary overflow.
        out[good] = np.clip((d[good] / norms[good, None]) @ (r / rn), -1, 1)
    return out


def zeno_scores(w, updates, ref_loss, rho=ZENO_RHO, lr=E2_LR):
    """E2-compatible Zeno score:
       L(w) - L(w + delta_i) - rho * ||delta_i / lr||^2.
    Pass the actual local LR explicitly in real training. Default .01 matches E2.
    This scores only; threshold-Zeno is NOT fixed-b=1 Zeno.
    """
    d = _matrix(updates, "updates")
    g = _vector(w, d.shape[1], "w")
    if not np.isfinite(g).all():
        raise ValueError("global parameters must be finite")
    if not np.isfinite(rho) or rho < 0 or not np.isfinite(lr) or lr <= 0:
        raise ValueError("rho must be finite and nonnegative; lr finite and positive")
    base = float(ref_loss(g.copy()))
    if not np.isfinite(base):
        raise ValueError("reference loss at global parameters must be finite")
    out = np.full(len(d), np.nan)
    for i, u in enumerate(d):
        if not np.isfinite(u).all():
            continue
        with np.errstate(over="ignore", invalid="ignore"):
            candidate = g + u
            penalty = rho * np.sum((u / lr) ** 2)
        if not np.isfinite(candidate).all() or not np.isfinite(penalty):
            continue
        loss = float(ref_loss(candidate))
        score = base - loss - penalty
        if np.isfinite(score):
            out[i] = score
    return out


class Smoother:
    """Per-run EMA. Invalid current observations stay NaN and do not poison
    subsequent EMA state. Do not reuse an instance across independent runs.
    """
    def __init__(self, beta=0.8):
        if not np.isfinite(beta) or not 0 <= beta < 1:
            raise ValueError("beta must be in [0, 1)")
        self.beta, self.state = float(beta), None

    def __call__(self, scores):
        s = np.asarray(scores, dtype=float)
        if s.ndim != 1 or not len(s):
            raise ValueError("scores must be a non-empty vector")
        if self.state is None:
            self.state = np.full(s.shape, np.nan)
        elif self.state.shape != s.shape:
            raise ValueError("score shape changed within EMA run")
        valid = np.isfinite(s)
        first = valid & ~np.isfinite(self.state)
        previous = valid & np.isfinite(self.state)
        self.state[first] = s[first]
        self.state[previous] = (self.beta * self.state[previous]
                                + (1 - self.beta) * s[previous])
        return np.where(valid, self.state, np.nan)


@dataclass
class Calibration:
    variant: str
    mu_site: np.ndarray
    mu_pool: float
    sd_pool: float
    var_a: float
    var_b: float
    k: float = 0.0

    def centre_spread(self, sigma):
        n = len(self.mu_site)
        s = _sigma(sigma, n)
        if self.variant not in VARIANTS:
            raise ValueError("unknown calibration variant")
        mu = (self.mu_site.copy() if self.variant in ("reference", "both")
              else np.full(n, self.mu_pool))
        if self.variant in ("noise", "both"):
            with np.errstate(over="ignore", invalid="ignore"):
                sd = np.sqrt(self.var_a + self.var_b * s ** 2)
        else:
            sd = np.full(n, self.sd_pool)
        if not np.isfinite(mu).all() or not np.isfinite(sd).all():
            raise ValueError("nonfinite calibration centre/spread")
        return mu, np.maximum(sd, 1e-6)

    def threshold(self, sigma):
        _sigma(sigma, len(self.mu_site))
        if self.variant == "original":
            return np.zeros(len(self.mu_site))
        mu, sd = self.centre_spread(sigma)
        tau = mu - self.k * sd
        if not np.isfinite(tau).all():
            raise ValueError("nonfinite calibrated threshold")
        return tau


def fit_calibration(runs, variant, target_frr=0.05, beta=None, burn_in=10):
    """Fit only on independent CLEAN score trajectories with stable site order.

    runs: iterable of (scores[rounds, sites], sigma[sites]).
    Nonfinite scores are rejected rather than silently imputed; the real runner
    must explicitly handle invalid/zero-reference rounds before calibration.
    The empirical quantile targets clean FRR, not malicious recall.
    """
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}")
    if not np.isfinite(target_frr) or not 0 < target_frr < 1:
        raise ValueError("target_frr must be strictly between 0 and 1")
    if not isinstance(burn_in, (int, np.integer)) or burn_in < 0:
        raise ValueError("burn_in must be a nonnegative integer")
    if beta is not None:
        Smoother(beta)
    S, G, n = [], [], None
    for scores, sigma in runs:
        scores = _matrix(scores, "calibration scores")
        if n is None:
            n = scores.shape[1]
        if scores.shape[1] != n:
            raise ValueError("site count changed across calibration runs")
        if not np.isfinite(scores).all():
            raise ValueError("calibration scores must be finite")
        sig = _sigma(sigma, n)
        if len(scores) <= burn_in:
            raise ValueError("each run must contain rounds after burn-in")
        if beta is not None:
            sm = Smoother(beta)
            scores = np.array([sm(row) for row in scores])
        kept = scores[burn_in:]
        S.append(kept)
        G.append(np.tile(sig, (len(kept), 1)))
    if not S:
        raise ValueError("calibration requires at least one clean run")
    S, G = np.vstack(S), np.vstack(G)
    if S.size < 2:
        raise ValueError("at least two calibration scores are required")
    mu_site = S.mean(axis=0)
    # Preserve the original nonnegative variance fit, around each site's centre.
    res2 = ((S - mu_site) ** 2).ravel()
    x = (G ** 2).ravel()
    if not np.isfinite(res2).all() or not np.isfinite(x).all():
        raise ValueError("calibration score/sigma magnitude is too large")
    if np.ptp(x) > 0:
        b, a = np.polyfit(x, res2, 1)
    else:
        if variant in ("noise", "both"):
            raise ValueError("noise-aware calibration requires varying sigma")
        a, b = res2.mean(), 0.0
    if b < 0:
        a, b = res2.mean(), 0.0
    elif a < 0:
        a, b = 0.0, (x @ res2) / (x @ x)
    cal = Calibration(variant, mu_site, float(S.mean()),
                      float(S.std(ddof=1)), float(a), float(b))
    if variant != "original":
        z = []
        for row, sig in zip(S, G):
            mu, sd = cal.centre_spread(sig)
            z.append((mu - row) / sd)
        cal.k = float(np.quantile(np.concatenate(z), 1 - target_frr))
    return cal


@dataclass
class CorrectionResult:
    delta: np.ndarray
    weights: np.ndarray
    rejected: np.ndarray
    flags: dict


def aggregate_result(updates, scores, threshold, ref_update=None, mode="fltrust"):
    """Aggregate threshold-admitted updates and return EFFECTIVE weights.

    Use the current raw vectors for validity checks even if scores are smoothed.
    FLTrust: weight by positive score margin and rescale to root length.
    Zeno threshold: equal weights among admitted finite updates. Unlike FLTrust,
    a finite zero delta may be admitted by a negative Zeno threshold.
    A zero/nonfinite FLTrust root or no usable mass gives a flagged no-op.
    """
    if mode not in ("fltrust", "zeno"):
        raise ValueError(f"unknown mode {mode!r}")
    d = _matrix(updates, "updates")
    n, dim = d.shape
    s = _vector(scores, n, "scores")
    tau = _vector(threshold, n, "threshold", scalar=True)
    if not np.isfinite(tau).all():
        raise ValueError("threshold must be finite")
    norms, vector_valid = _norms(d)
    with np.errstate(over="ignore", invalid="ignore"):
        margin = s - tau
    valid = vector_valid & np.isfinite(s) & np.isfinite(margin)
    flags = {"mode": mode, "invalid_indices": np.flatnonzero(~valid).tolist()}

    def noop(reason):
        flags[reason] = True
        flags["no_update"] = True
        return CorrectionResult(np.zeros(dim), np.zeros(n),
                                np.ones(n, dtype=bool), flags)

    if mode == "fltrust":
        if ref_update is None:
            raise ValueError("fltrust mode needs ref_update")
        r = _vector(ref_update, dim, "ref_update")
        with np.errstate(over="ignore", invalid="ignore"):
            rn = np.linalg.norm(r)
        if not np.isfinite(r).all() or not np.isfinite(rn):
            return noop("root_nonfinite")
        if rn <= NORM_EPS:
            return noop("root_zero_norm")
        zero_updates = vector_valid & (norms <= NORM_EPS)
        flags["zero_norm_indices"] = np.flatnonzero(zero_updates).tolist()
        valid &= ~zero_updates
    keep = valid & (margin > 0)
    if not keep.any():
        return noop("all_rejected")
    weights = np.zeros(n)
    if mode == "fltrust":
        masses = margin[keep]
        largest = masses.max()
        scaled = masses / largest
        # Match baseline no-trust rule without overflowing a raw mass sum.
        if largest <= NORM_EPS / scaled.sum():
            return noop("all_zero_trust")
        weights[keep] = scaled / scaled.sum()
    else:
        weights[keep] = 1.0 / int(keep.sum())

    # Report exactly the clients that contributed; drop negligible weights
    # under the baseline's rejection tolerance and renormalize.
    weights[weights <= WEIGHT_TOL] = 0
    active = weights > 0
    if not active.any():
        return noop("all_rejected")
    weights /= weights.sum()
    # Slice out invalid/rejected updates, avoiding zero * NaN contamination.
    accepted = d[active]
    if mode == "fltrust":
        accepted = (accepted / norms[active, None]) * rn
    delta = weights[active] @ accepted
    if not np.isfinite(delta).all():
        return noop("nonfinite_aggregate")
    flags["no_update"] = False
    return CorrectionResult(delta, weights, ~active, flags)


def aggregate(updates, scores, threshold, ref_update=None, mode="fltrust"):
    """Compatibility wrapper: return (global_update, rejected_mask)."""
    r = aggregate_result(updates, scores, threshold, ref_update, mode)
    return r.delta, r.rejected


def rejection_metrics(rejected, attacker=None, main_sites=(0, 1, 3)):
    """Round/client rejection metrics; unavailable denominators are NaN.

    Site order: Cleveland, Hungary, Switzerland, VA. With four sites,
    main_sites excludes Switzerland; both FRRs exclude the attacker.
    """
    r = _matrix(rejected, "rejected")
    if not np.isin(r, [0, 1]).all():
        raise ValueError("rejection mask must be binary")
    if attacker is not None and (not isinstance(attacker, (int, np.integer))
                                 or not 0 <= attacker < r.shape[1]):
        raise ValueError("attacker index out of range")
    main_sites = tuple(main_sites)
    if len(set(main_sites)) != len(main_sites) or any(
        not isinstance(i, (int, np.integer)) or not 0 <= i < r.shape[1]
        for i in main_sites
    ):
        raise ValueError("main_sites must contain unique valid indices")
    honest = [i for i in range(r.shape[1]) if i != attacker]
    main = [i for i in main_sites if i != attacker]
    def mean_for(indices):
        return float(r[:, indices].mean()) if indices else np.nan
    return {"frr_all_sites": mean_for(honest),
            "frr_main_sites": mean_for(main),
            "malicious_recall": np.nan if attacker is None else float(r[:, attacker].mean()),
            "per_site_rejection": r.mean(axis=0)}
