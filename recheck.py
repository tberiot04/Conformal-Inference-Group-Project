"""
recheck.py -- second-level checks on the actual Simulation 2 designs.

For p in {5, 30, 45, 80} (n = 100) and four responses (b = 0 and b = b80, Gaussian and
Cauchy errors), each fast test is compared with a slow, literal implementation fed the
same permutations. Writes results/recheck.csv.
"""
import numpy as np
import pandas as pd
import tests as T
import benchmark as Bm
from common import rng_for, errors, RESULTS

rows = []
B, K, M = 199, 19, 19

for p in [5, 30, 45, 80]:
    d, G, info = Bm.setup(p)
    n = d.n
    E = np.column_stack([errors("gaussian", n, 2, rng_for("recheck", p, "g")),
                         errors("cauchy", n, 2, rng_for("recheck", p, "c"))])
    Y = E + np.array([0, info["b80"], 0, info["b80"]])[None, :] * d.Z[:, None]
    A = np.column_stack([d.X, d.Z])

    # FL: refit the full model for every permuted response
    pf = T.fl_pvalues(d, Y, [0.0], B, np.random.default_rng(1))[0.0]
    r = np.random.default_rng(1)
    perms = [r.permutation(n) for _ in range(B)]

    def abs_t(y):
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        res = y - A @ coef
        s2 = res @ res / (n - d.p - 1)
        cov = s2 * np.linalg.pinv(A.T @ A)
        return abs(coef[-1]) / np.sqrt(cov[-1, -1])
    slow = []
    for j in range(Y.shape[1]):
        y = Y[:, j]
        c0, *_ = np.linalg.lstsq(d.X, y, rcond=None)
        fit, res = d.X @ c0, y - d.X @ c0
        t0 = abs_t(y)
        slow.append((1 + sum(abs_t(fit + res[q]) >= t0 * (1 - 1e-9) for q in perms)) / (B + 1))
    rows.append({"p": p, "test": "fl", "max_abs_diff": float(np.max(np.abs(pf - slow))),
                 "fast": list(np.round(pf, 4))})

    # PALMRT: port of Guan's C++ reference (it appends its own column of ones)
    if T.palmrt_runs(d):
        pp = T.palmrt_pvalues(T.Design(np.column_stack([d.X, np.ones(n)]), d.Z), Y, [0.0], B,
                              np.random.default_rng(2))[0.0]
        pp2 = T.palmrt_pvalues(d, Y, [0.0], B, np.random.default_rng(2))[0.0]
        r = np.random.default_rng(2)
        ref = T.palmrt_reference(d.Z, Y, d.X, [r.permutation(n) for _ in range(B)])
        rows.append({"p": p, "test": "palmrt", "max_abs_diff": float(max(np.max(np.abs(pp - ref)),
                                                                          np.max(np.abs(pp2 - ref)))),
                     "fast": list(np.round(pp2, 4))})

    # RPT: explicit projection matrices
    if T.rpt_runs(d):
        pr = T.rpt_pvalues(d, Y, [0.0], K, np.random.default_rng(3))[0.0]
        sig = T.rpt_group(n, K, np.random.default_rng(3))
        slow = []
        for j in range(Y.shape[1]):
            y = Y[:, j]
            a, c = [], []
            for s in sig:
                C = np.column_stack([d.X, d.X[s]])
                V = np.eye(n) - C @ np.linalg.pinv(C)
                a.append(abs((V @ d.Z) @ y)); c.append(abs((V @ d.Z) @ y[s]))
            slow.append((1 + np.sum(np.array(c) >= min(a))) / (K + 1))
        rows.append({"p": p, "test": "rpt", "max_abs_diff": float(np.max(np.abs(pr - slow))),
                     "fast": list(np.round(pr, 4))})

    # CPT: port of Lei and Bickel's CPT() with the searched order, checking the constraints on eta
    if G is not None:
        pc = T.cpt_pvalues_from_G(G, d.Z, Y, [0.0])[0.0]
        order, _, _ = T.cpt_order_search(T.cpt_columns(d), M, Bm.CPT_EVALS, rng_for("bench-cpt-order", p))
        Xc = T.cpt_columns(d)[order]
        eta, O = T.cpt_eta(Xc, M)
        S = T.shift_index(n, M)
        # constraints: eta' Pi_j X equal for all j, eta' Pi_j Z equal for j >= 1
        PX = np.array([eta @ d.X[order][S[i]] for i in range(M + 1)])
        PZ = np.array([eta @ d.Z[order][S[i]] for i in range(M + 1)])
        slow = []
        for j in range(Y.shape[1]):
            y = Y[order, j]
            st = np.array([np.sum(y[S[i]] * eta) for i in range(M + 1)])
            st = np.abs(st - np.median(st))
            slow.append(np.sum(st >= st[0]) / (M + 1))
        rows.append({"p": p, "test": "cpt", "max_abs_diff": float(np.max(np.abs(pc - slow))),
                     "fast": list(np.round(pc, 4)),
                     "eta_X_spread": float(np.ptp(PX, axis=0).max()),
                     "eta_Z_spread_j>=1": float(np.ptp(PZ[1:])),
                     "eta_Z_gap": float(PZ[0] - PZ[M])})
    print(rows[-4:] if p != 5 else rows, flush=True)

pd.DataFrame(rows).to_csv(f"{RESULTS}/recheck.csv", index=False)
print(pd.DataFrame(rows).to_string())
