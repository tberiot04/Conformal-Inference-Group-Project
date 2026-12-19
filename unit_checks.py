"""
unit_checks.py -- correctness checks for tests.py. Writes results/unit_checks.csv.

1. Invariance: p-values do not change when X gamma is added to Y (same permutations).
2. Each fast (batched) test agrees with a slow, literal implementation fed the same
   permutations. The fast functions are called exactly as in the benchmark: errors E
   plus a list of signal values bs, so the b != 0 algebra is exercised; the slow
   versions are given the explicit responses Y = E + b Z.
   - OLS: lstsq fit of [X, Z].
   - FL: refit of the full model for every permuted response.
   - PALMRT: port of Guan's C++ reference (PREGS).
   - RPT: explicit projection matrices; both rpt_pvalues (one group) and
     rpt_pvalues_fresh (a new group per replication, the benchmark's version).
   - CPT: eta computed independently of tests.py, from explicit permutation matrices,
     the raw columns of X (intercept included) and the null space of the constraint
     matrix; the p-values follow the definition in Lei and Bickel (2021).
   Two designs: n = 60 and n = 63 (63 is not a multiple of m + 1 = 20, so the last
   three rows stay fixed under the CPT shifts).
"""
import numpy as np
import pandas as pd
from scipy.linalg import null_space
import tests as T
from common import RESULTS

rows = []
BS = [0.0, 0.7, -2.3]
B, K, M = 199, 19, 19


def record(check, test, n, diff):
    rows.append({"check": check, "test": test, "n": n, "max_abs_diff": float(diff)})
    print(f"{check:45s} {test:8s} n={n:3d} {diff:.2e}")


def abs_t(A, y, df):
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    res = y - A @ coef
    cov = (res @ res / df) * np.linalg.pinv(A.T @ A)
    return abs(coef[-1]) / np.sqrt(cov[-1, -1])


def cpt_independent(X, Z, Y, order, m):
    """Lei and Bickel's CPT from first principles, for one ordering of the rows."""
    n = len(Z)
    q = n // (m + 1)
    tn = (m + 1) * q
    P = []
    for j in range(m + 1):
        Pj = np.eye(n)
        Pj[:tn, :tn] = 0.0
        for i in range(tn):
            Pj[i, (i + j * q) % tn] = 1.0
        P.append(Pj)
    Xo, Zo, Yo = X[order], Z[order], Y[order]
    cons = [(P[j] - P[m]) @ Xo for j in range(m)] + [((P[j] - P[m]) @ Zo)[:, None] for j in range(1, m)]
    N = null_space(np.column_stack(cons).T)
    v = N @ (N.T @ ((P[0] - P[m]) @ Zo))         # maximiser of eta'(P_0 - P_m)Z on the unit sphere
    eta = v / np.linalg.norm(v)
    S = np.array([eta @ (P[j] @ Yo) for j in range(m + 1)])
    Tj = np.abs(S - np.median(S, axis=0))
    return eta, np.sum(Tj >= Tj[0] * (1 - 1e-9), axis=0) / (m + 1)


for n in [60, 63]:
    rng0 = np.random.default_rng(n)
    p = 3
    X = np.column_stack([np.ones(n), rng0.standard_normal((n, p - 1))])
    Z = X[:, 1] * 0.5 + rng0.standard_normal(n)
    d = T.Design(X, Z)
    E = rng0.standard_normal((n, 8))
    gamma = 50 * rng0.standard_normal(p)
    A = np.column_stack([X, Z])

    # 1. invariance
    Ys = E + 0.7 * Z[:, None]
    Ys2 = Ys + (X @ gamma)[:, None]
    for name, f in [("ols", lambda e, r: T.ols_pvalues(d, e, [0.0])),
                    ("fl", lambda e, r: T.fl_pvalues(d, e, [0.0], B, r)),
                    ("palmrt", lambda e, r: T.palmrt_pvalues(d, e, [0.0], B, r)),
                    ("rpt", lambda e, r: T.rpt_pvalues(d, e, [0.0], K, r))]:
        record("invariance to X gamma", name, n,
               np.max(np.abs(f(Ys, np.random.default_rng(5))[0.0] - f(Ys2, np.random.default_rng(5))[0.0])))
    order = np.random.default_rng(3).permutation(n)
    G, _ = T.cpt_matrix(d, order, M)
    record("invariance to X gamma", "cpt", n,
           np.max(np.abs(T.cpt_pvalues_from_G(G, Z, Ys, [0.0])[0.0] - T.cpt_pvalues_from_G(G, Z, Ys2, [0.0])[0.0])))

    # 2. fast (E, bs) against slow (explicit Y = E + b Z)
    fast = {"ols": T.ols_pvalues(d, E, BS),
            "fl": T.fl_pvalues(d, E, BS, B, np.random.default_rng(11)),
            "palmrt": T.palmrt_pvalues(T.Design(np.column_stack([X, np.ones(n)]), Z), E, BS, B,
                                       np.random.default_rng(9)),
            "rpt": T.rpt_pvalues(d, E, BS, K, np.random.default_rng(13)),
            "rpt_fresh": T.rpt_pvalues_fresh(d, E, BS, [T.rpt_vectors(d, K, np.random.default_rng(100 + r))
                                                        for r in range(E.shape[1])]),
            "cpt": T.cpt_pvalues_from_G(G, Z, E, BS)}
    r = np.random.default_rng(11)
    fl_perms = [r.permutation(n) for _ in range(B)]
    r = np.random.default_rng(9)
    pal_perms = [r.permutation(n) for _ in range(B)]
    sig_one = T.rpt_group(n, K, np.random.default_rng(13))
    sig_fresh = [T.rpt_group(n, K, np.random.default_rng(100 + j)) for j in range(E.shape[1])]
    diff = {k: 0.0 for k in fast}
    eta_fast = T.cpt_eta(T.cpt_columns(d)[order], M)[0]
    eta_ind, _ = cpt_independent(X, Z, E[:, :1], order, M)
    for b in BS:
        Y = E + b * Z[:, None]
        slow = {k: [] for k in fast}
        for j in range(E.shape[1]):
            y = Y[:, j]
            t0 = abs_t(A, y, n - p - 1)
            slow["ols"].append(2 * T.stats.t.sf(t0, n - p - 1))
            c0, *_ = np.linalg.lstsq(X, y, rcond=None)
            fit, res = X @ c0, y - X @ c0
            slow["fl"].append((1 + sum(abs_t(A, fit + res[q], n - p - 1) >= t0 * (1 - 1e-9) for q in fl_perms)) / (B + 1))
            for key, sig in [("rpt", sig_one), ("rpt_fresh", sig_fresh[j])]:
                a, bb = [], []
                for s in sig:
                    tmp = np.column_stack([X, X[s]])
                    vz = (np.eye(n) - tmp @ np.linalg.pinv(tmp)) @ Z
                    a.append(abs(vz @ y)); bb.append(abs(vz @ y[s]))
                slow[key].append((1 + np.sum(np.array(bb) >= min(a) * (1 - 1e-9))) / (K + 1))
            slow["cpt"].append(cpt_independent(X, Z, y, order, M)[1])
        slow["palmrt"] = T.palmrt_reference(Z, Y, X, pal_perms)
        for k in fast:
            diff[k] = max(diff[k], np.max(np.abs(np.asarray(slow[k]) - fast[k][b])))
    label = {"ols": "agrees with lstsq fit", "fl": "agrees with direct refit",
             "palmrt": "agrees with Guan reference (PREGS)", "rpt": "agrees with direct projection",
             "rpt_fresh": "agrees with direct projection (new group each)",
             "cpt": "agrees with independent CPT"}
    for k in fast:
        record(label[k] + ", b in {0, 0.7, -2.3}", k, n, diff[k])
    record("CPT eta: tests.py vs null-space solution", "cpt", n,
           min(np.max(np.abs(eta_fast - eta_ind)), np.max(np.abs(eta_fast + eta_ind))))

pd.DataFrame(rows).to_csv(f"{RESULTS}/unit_checks.csv", index=False)
bad = [r for r in rows if not (r["max_abs_diff"] < 1e-10)]
print("all checks pass" if not bad else f"FAILED: {bad}")
