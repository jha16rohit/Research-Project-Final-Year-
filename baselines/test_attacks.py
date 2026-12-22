# Run:  python -m baselines.test_attacks
import numpy as np
from baselines.attacks import label_flip, sign_reverse

y = np.array([0.0, 1.0, 1.0])
assert np.array_equal(label_flip(y), [1, 0, 0]) and np.array_equal(y, [0, 1, 1])
assert np.array_equal(label_flip(label_flip(y)), y)
d = np.array([[1.0, -2.0], [3.0, 4.0]])
assert np.array_equal(sign_reverse(d, 1), [[1, -2], [-3, -4]])
assert np.array_equal(sign_reverse(d, 0, scale=2), [[-2, 4], [3, 4]])
assert np.array_equal(d, [[1, -2], [3, 4]])          # input unchanged
print("ALL ATTACK TESTS PASSED")