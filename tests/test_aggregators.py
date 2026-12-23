# test_aggregators.py
# PURPOSE: Toy tests with answers worked out BY HAND, as the plan requires
# (aggregation, no mutation, zero deltas, ties, all-zero trust).
# Run from FINAL YEAR:  python -m baselines.test_aggregators
# It prints "ALL TESTS PASSED" or stops at the first wrong answer.

import numpy as np
from baselines import aggregators as A

close = lambda a, b: np.allclose(a, b, atol=1e-9)

# 1. FedAvg: updates [1,0] and [3,0] with 1 and 3 patients -> (1*1 + 3*3)/4 = [2.5, 0]
r = A.fedavg([[1, 0], [3, 0]], [1, 3])
assert close(r.delta, [2.5, 0]) and close(r.weights, [0.25, 0.75])

# 2. Median of 4 hospitals: coordinate 0 values 1,2,3,100 -> (2+3)/2 = 2.5
r = A.coord_median([[1, 0], [2, 0], [3, 0], [100, 0]])
assert close(r.delta, [2.5, 0]) and r.weights is None

# 3. Trimmed mean trim=1 on 5 hospitals: values 1,2,3,4,100 -> mean(2,3,4) = 3
r = A.trimmed_mean([[1], [2], [3], [4], [100]], trim=1)
assert close(r.delta, [3])
#    with 4 hospitals trim=1 equals the median (documented in the code)
d4 = [[1, 5], [2, 6], [3, 7], [100, 8]]
assert close(A.trimmed_mean(d4, 1).delta, A.coord_median(d4).delta)

# 4. FLTrust worked example. Root update [1,0].
#    a=[2,0]  cosine 1      -> trust 1,        rescaled to [1,0]
#    b=[0,3]  cosine 0      -> trust 0
#    c=[-1,0] cosine -1     -> trust 0 (negative trust is clipped to 0)
#    d=[1,1]  cosine 0.7071 -> trust 0.7071,   rescaled to [0.7071,0.7071]
#    combined = (1*[1,0] + 0.7071*[0.7071,0.7071]) / 1.7071 = [0.87868, 0.29289]
s = 2 ** -0.5
r = A.fltrust([[2, 0], [0, 3], [-1, 0], [1, 1]], [1, 0])
assert close(r.delta, [(1 + 0.5) / (1 + s), 0.5 / (1 + s)])
assert close(r.weights, [1 / (1 + s), 0, 0, s / (1 + s)])
assert list(A.rejected(r.weights)) == [False, True, True, False]

# 5. FLTrust fallbacks: all trust zero, zero root update, zero-length client update
r = A.fltrust([[0, 1], [-1, 0]], [1, 0])
assert r.flags.get("all_zero_trust") and close(r.delta, [0, 0]) and close(r.weights, [0, 0])
r = A.fltrust([[1, 0], [0, 1]], [0, 0])
assert r.flags.get("root_zero_norm") and close(r.delta, [0, 0])
r = A.fltrust([[0, 0], [1, 0]], [1, 0])
assert close(r.weights, [0, 1]) and close(r.delta, [1, 0])

# 6. Zeno on a toy loss L(w) = |w - [1,1]|^2, global model [0,0] (L = 2), rho = 0, lr = 1
loss = lambda w: float(np.sum((np.asarray(w) - 1.0) ** 2))
deltas = [[0.5, 0.5], [-1, -1], [0, 0]]
#    good [0.5,0.5]: L=0.5 -> score 1.5 ; bad [-1,-1]: L=8 -> score -6 ; neutral: score 0
r = A.zeno(deltas, loss, [0, 0], b=1, rho=0.0)
assert close(r.flags["scores"], [1.5, -6, 0])
assert close(r.weights, [0.5, 0, 0.5]) and close(r.delta, [0.25, 0.25])
#    the norm penalty: rho=1 subtracts |update|^2 -> good: 1.5-0.5 = 1.0
r = A.zeno(deltas, loss, [0, 0], b=1, rho=1.0)
assert close(r.flags["scores"], [1.0, -8, 0])
#    b=0 keeps everybody with equal weight
r = A.zeno(deltas, loss, [0, 0], b=0, rho=0.0)
assert close(r.weights, [1 / 3] * 3)
#    ties: two identical updates, b=1 -> the one with the HIGHER index is dropped
r = A.zeno([[0.5, 0.5], [0.5, 0.5], [-1, -1]], loss, [0, 0], b=1, rho=0.0)
assert close(r.weights, [0.5, 0.5, 0])
r = A.zeno([[0.5, 0.5], [0.5, 0.5]], loss, [0, 0], b=1, rho=0.0)
assert close(r.weights, [1, 0])

# 7. All-zero updates: nothing moves under any rule
z = np.zeros((4, 3))
assert close(A.fedavg(z, [1, 2, 3, 4]).delta, 0) and close(A.coord_median(z).delta, 0)
assert close(A.trimmed_mean(z, 1).delta, 0) and close(A.fltrust(z, [1, 0, 0]).delta, 0)
assert close(A.zeno(z, loss, [0, 0, 0], b=1, rho=0.0).delta, 0)

# 8. No mutation: inputs are identical after every call
rng = np.random.default_rng(0)
D = rng.normal(size=(4, 5)); root = rng.normal(size=5); g = rng.normal(size=5)
n = np.array([10.0, 20, 30, 40]); D0, root0, g0, n0 = D.copy(), root.copy(), g.copy(), n.copy()
A.fedavg(D, n); A.coord_median(D); A.trimmed_mean(D, 1); A.fltrust(D, root)
A.zeno(D, lambda w: float(np.sum(w ** 2)), g, b=1)
assert (D == D0).all() and (root == root0).all() and (g == g0).all() and (n == n0).all()

# 9. Helper: attenuation = weight / FedAvg share
assert close(A.attenuation([0.5, 0.5], [1, 3]), [2.0, 2 / 3])

print("ALL TESTS PASSED")
