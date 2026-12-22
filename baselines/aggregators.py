# aggregators.py
# PURPOSE: Task T13 - the server-side "how do we combine the hospitals' updates" rules.
# Every function takes the hospitals' updates (one row per hospital; an update is
# "new model weights minus the model the server sent", also called a delta) and returns
#   .delta   = the single combined update the server applies
#   .weights = how much each hospital counted (adds up to 1; a weight of 0 means the
#              server REJECTED that hospital this round). None for the rules that work
#              number-by-number (median, trimmed mean) and have no per-hospital weight.
#   .flags   = extra information for the log (scores, warnings)
# This file only needs numpy. It never changes the arrays you pass in.
#
#   fedavg        plain average, bigger hospitals count more
#   coord_median  middle value of every weight number across hospitals
#   trimmed_mean  drop the highest and lowest value of every number, average the rest
#   fltrust       trust = how well a hospital's direction agrees with a server-side
#                 "root update" learned from the public reference records (FLTrust)
#   zeno          score = how much the update lowers the loss on the reference records,
#                 minus a penalty for big updates; drop the b worst hospitals (Zeno)

from dataclasses import dataclass, field
import numpy as np

TOL = 1e-12            # weights at or below this count as "rejected"


@dataclass
class AggResult:
    delta: np.ndarray
    weights: object = None                  # np.ndarray of shape (K,) or None
    flags: dict = field(default_factory=dict)


def _copy(x):
    return np.array(x, dtype=float, copy=True)   # work on a copy, never on the caller's data


def fedavg(deltas, counts):
    """Average weighted by each hospital's number of training patients."""
    d, n = _copy(deltas), _copy(counts)
    w = n / n.sum()
    return AggResult(w @ d, w)


def coord_median(deltas):
    """Median of each coordinate. With 4 hospitals this is the mean of the middle two."""
    d = _copy(deltas)
    return AggResult(np.median(d, axis=0), None)


def trimmed_mean(deltas, trim=1):
    """Per coordinate: remove the `trim` smallest and `trim` largest, average the rest.
    NOTE: with 4 hospitals and trim=1 this equals the median."""
    d = _copy(deltas)
    k = len(d)
    if not 0 <= trim or not 2 * trim < k:
        raise ValueError("trim must satisfy 2*trim < number of hospitals")
    kept = np.sort(d, axis=0)[trim:k - trim]
    return AggResult(kept.mean(axis=0), None)


def fltrust(deltas, root_delta, eps=1e-12):
    """FLTrust.
    1. trust of hospital i = max(0, cosine(update_i, root_update))   (never negative)
    2. every update is rescaled to the same length as the root update
    3. combined update = trust-weighted average of the rescaled updates
    Safety rules (documented fallbacks):
      - a hospital whose update has length 0 gets trust 0
      - if the root update has length 0, or every trust is 0, the server applies
        NO update this round (global model unchanged) and flags it."""
    d, r = _copy(deltas), _copy(root_delta)
    k = len(d)
    rn = np.linalg.norm(r)
    zeros = np.zeros(d.shape[1])
    if rn <= eps:
        return AggResult(zeros, np.zeros(k), {"root_zero_norm": True})
    norms = np.linalg.norm(d, axis=1)
    cos = np.where(norms > eps, (d @ r) / (np.maximum(norms, eps) * rn), 0.0)
    trust = np.maximum(cos, 0.0)
    if trust.sum() <= eps:
        return AggResult(zeros, np.zeros(k), {"all_zero_trust": True, "cosine": cos})
    rescaled = d * (rn / np.maximum(norms, eps))[:, None]
    w = trust / trust.sum()
    return AggResult(w @ rescaled, w, {"cosine": cos})


def zeno(deltas, loss_fn, global_params, b=1, rho=5e-5, lr=1.0):
    """Zeno.
    score_i = loss(global) - loss(global + update_i) - rho * |update_i / lr|^2
    (loss is measured on the public reference records; lr is the local learning rate,
    which turns an update back into a gradient-sized number as in the Zeno paper.)
    The b lowest scores are dropped; the rest are averaged with equal weight.
    Ties are broken in favour of the lower hospital index, so results are repeatable.
    With NO attacker, b=1 still drops one hospital: that is a FORCED honest rejection,
    and it must be reported as such. b=0 keeps everybody (diagnostic)."""
    d, g = _copy(deltas), _copy(global_params)
    k = len(d)
    if not 0 <= b < k:
        raise ValueError("b must satisfy 0 <= b < number of hospitals")
    base = loss_fn(g)
    decrease = np.array([base - loss_fn(g + di) for di in d])
    penalty = np.array([rho * float(np.sum((di / lr) ** 2)) for di in d])
    scores = decrease - penalty
    order = np.argsort(-scores, kind="stable")          # best first, ties -> lower index
    keep = order[:k - b]
    w = np.zeros(k)
    w[keep] = 1.0 / len(keep)
    return AggResult(w @ d, w, {"scores": scores, "decrease": decrease,
                                "penalty": penalty, "kept": sorted(int(i) for i in keep)})


# ---------- helpers used by the metrics ----------
def rejected(weights):
    """True for every hospital whose weight is zero (that is what 'rejected' means)."""
    return np.asarray(weights) <= TOL


def attenuation(weights, counts):
    """Weight the hospital got divided by the share plain FedAvg would have given it.
    1.0 = same as FedAvg, below 1 = counted for less, 0 = rejected."""
    n = np.asarray(counts, dtype=float)
    return np.asarray(weights) / (n / n.sum())
