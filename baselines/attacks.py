# attacks.py   (Task T14) - the two simulated poisoning attacks.
#   A1 label flip   : the attacker trains on flipped labels, through the SAME clipping
#                     and noise as honest hospitals.
#   A2 sign reversal: the attacker's update is reversed AFTER the DP release.
# The attacker's epsilon is NOT part of the privacy guarantee. Nothing is changed in place.
import numpy as np


def label_flip(y):
    """A1: 0 becomes 1 and 1 becomes 0 (works for numpy arrays and torch tensors)."""
    return 1 - y


def sign_reverse(deltas, attacker, scale=1.0):
    """A2: replace the attacker's row by -scale * its update. Returns a copy."""
    d = np.array(deltas, dtype=float, copy=True)
    d[attacker] = -scale * d[attacker]
    return d