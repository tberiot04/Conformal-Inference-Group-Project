"""
tests.py -- the four tests of H0: b = 0 in  Y = X beta + Z b + eps  (eps exchangeable),
plus the OLS t-test as a benchmark.

Every test is written for a BLOCK of responses at once. A block is described by
    E   : n x R matrix of error vectors (one column per replication)
    bs  : list of values of b
and the responses are Y = Z b + E (beta = 0). Each statistic below is unchanged
when X beta is added to Y (checked in unit_checks.py), so beta = 0 loses nothing.
Because Y is linear in b, one set of permutations serves every value of b, and
the expensive products are computed once per block.

Within a block the same random permutations are used for all R columns. Each
column is still tested with permutations drawn independently of its own Y,
which is all the validity argument needs.

Convention for permutations: y[perm] means "entry i of the new vector is entry
perm[i] of y".
"""

import numpy as np
from scipy import stats

TIE = 1e-9   # relative tolerance: permuted statistics this close to the observed one count as ties


# ---------------------------------------------------------------------------
# linear algebra
# ---------------------------------------------------------------------------

def basis(A, tol=1e-10):
    """Orthonormal basis of col(A), robust to rank deficiency (SVD, like the PALMRT reference code).
    The columns are scaled to unit norm first (zero columns dropped): this leaves col(A)
    unchanged but makes the rank decision independent of the units of each column."""
    A = np.asarray(A, float).reshape(len(A), -1)
    nrm = np.linalg.norm(A, axis=0)
    keep = nrm > 0
    if not keep.any():
        return np.zeros((A.shape[0], 0))
    U, s, _ = np.linalg.svd(A[:, keep] / nrm[keep], full_matrices=False)
    return U[:, s > tol * s[0]]


def resid(Q, v):
    """(I - Q Q') v for an orthonormal Q; v may be a vector or a matrix."""
    return v - Q @ (Q.T @ v)


class Design:
    """Everything that depends only on (X, Z)."""

    def __init__(self, X, Z):
        self.X = np.asarray(X, float)
        self.Z = np.asarray(Z, float)
        self.n = self.X.shape[0]
        self.Q = basis(self.X)
        self.p = self.Q.shape[1]                     # p = rank(X)
        self.MZ = resid(self.Q, self.Z)
        self.zz = float(self.MZ @ self.MZ)
        self.df = self.n - self.p - 1

    def bhat(self, Y):
        """OLS coefficient of Z (Frisch-Waugh-Lovell)."""
        return (self.MZ @ resid(self.Q, Y)) / self.zz


# ---------------------------------------------------------------------------
# OLS t-test (benchmark)
# ---------------------------------------------------------------------------

def t_from_parts(num, ss, zz, df):
    """|t| for Z given num = MZ'MY and ss = ||MY||^2."""
    rss = np.maximum(ss - num ** 2 / zz, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.abs(num) / np.sqrt(zz * rss / df)
    return np.where(np.abs(num) == 0, 0.0, np.nan_to_num(t, nan=0.0, posinf=np.inf))


def ols_pvalues(d, E, bs):
    if d.df <= 0:
        raise ValueError("OLS t-test needs n > p + 1")
    R = resid(d.Q, E)
    nE = d.MZ @ R
    sE = np.sum(R * R, axis=0)
    out = {}
    for b in bs:
        num = nE + b * d.zz
        ss = sE + 2 * b * nE + b * b * d.zz
        out[b] = 2 * stats.t.sf(t_from_parts(num, ss, d.zz, d.df), d.df)
    return out


# ---------------------------------------------------------------------------
# Freedman-Lane
# ---------------------------------------------------------------------------

def fl_pvalues(d, E, bs, B, rng):
    """
    Freedman and Lane (1983). Fit the reduced model Y ~ X, permute its residuals
    r = MY, add them back to the fitted values, refit the full model and record |t|.
    Since M(HY + P r) = M P r, only M P r is needed.
    With r = ME + b MZ:  M P r = A + b c,  A = M P (ME),  c = M P MZ.
    """
    if d.df < 1:
        return None
    n = d.n
    R = resid(d.Q, E)
    nE = d.MZ @ R
    sE = np.sum(R * R, axis=0)
    t_obs = {b: t_from_parts(nE + b * d.zz, sE + 2 * b * nE + b * b * d.zz, d.zz, d.df) for b in bs}
    count = {b: np.zeros(E.shape[1], dtype=np.int64) for b in bs}
    for _ in range(B):
        perm = rng.permutation(n)
        A = resid(d.Q, R[perm])
        c = resid(d.Q, d.MZ[perm])
        nA = d.MZ @ A
        sA = np.sum(A * A, axis=0)
        cA = c @ A
        nc = float(d.MZ @ c)
        cc = float(c @ c)
        for b in bs:
            num = nA + b * nc
            ss = sA + 2 * b * cA + b * b * cc
            tb = t_from_parts(num, ss, d.zz, d.df)
            count[b] += tb >= t_obs[b] * (1 - TIE)
    return {b: (1 + count[b]) / (B + 1) for b in bs}


# ---------------------------------------------------------------------------
# PALMRT
# ---------------------------------------------------------------------------

def palmrt_vectors(d, perm):
    """
    For a permutation pi, the two competing models are
        Y ~ X + X[pi] + Z        and        Y ~ X + X[pi] + Z[pi].
    Both contain A = [X, X[pi]]. With u = (I - H_A) Z / ||.|| and v = (I - H_A) Z[pi] / ||.||,
        RSS(Z model) = RSS_A - (u'Y)^2,   RSS(Z[pi] model) = RSS_A - (v'Y)^2,
    so the comparison only needs u and v.
    """
    QA = basis(np.column_stack([d.X, d.X[perm]]))
    u = resid(QA, d.Z)
    v = resid(QA, d.Z[perm])
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    u = u / nu if nu > 1e-10 * np.linalg.norm(d.Z) else np.zeros_like(u)
    v = v / nv if nv > 1e-10 * np.linalg.norm(d.Z) else np.zeros_like(v)
    return u, v


def has_intercept(d):
    """True when the constant vector lies in col(X) (an explicit intercept or dummies adding to 1)."""
    return np.linalg.norm(resid(d.Q, np.ones(d.n))) < 1e-8 * np.sqrt(d.n)


def palmrt_runs(d):
    """Two residual directions must remain outside [X, X pi] for the two models to differ.
    [X, X pi] has rank at most 2p - 1 when 1 is in col(X) (the constant is shared), so
    n > 2p is needed; without an intercept the rank can reach 2p and n >= 2p + 2 is needed."""
    return d.n >= 2 * d.p + (1 if has_intercept(d) else 2)


def palmrt_pvalues(d, E, bs, B, rng):
    """Guan (2024), Algorithm 1: p = (1 + sum_b omega_b) / (B + 1),
    omega_b = 1 if the permuted model fits strictly better, 1/2 on a tie."""
    if not palmrt_runs(d):
        return None
    U = np.empty((B, d.n))
    V = np.empty((B, d.n))
    for j in range(B):
        U[j], V[j] = palmrt_vectors(d, rng.permutation(d.n))
    uE, vE = U @ E, V @ E
    uZ, vZ = U @ d.Z, V @ d.Z
    out = {}
    for b in bs:
        gr = (uE + b * uZ[:, None]) ** 2
        gp = (vE + b * vZ[:, None]) ** 2
        tol = TIE * np.maximum(gr, gp)
        omega = (gp > gr + tol) + 0.5 * (np.abs(gp - gr) <= tol)
        out[b] = (1 + omega.sum(axis=0)) / (B + 1)
    return out


def palmrt_reference(x, Y, Zn, seqs):
    """
    Line-by-line port of permutation_PREGSjoint() from Guan's PREGS package
    (alg_implementation.cpp). x = tested regressor, Zn = nuisance design WITHOUT the
    extra intercept (PREGtest appends a column of ones), seqs = list of permutations.
    Used only to check palmrt_pvalues on identical permutations.
    """
    N, Mc = Y.shape
    Zf = np.column_stack([Zn, np.ones(N)])
    p = Zf.shape[1]
    pv = np.zeros(Mc)
    for seq in seqs:
        Zperm = Zf[seq]
        U = basis(np.column_stack([Zf, Zperm]))
        yresid = Y - U @ (U.T @ Y)
        xresid = x - U @ (U.T @ x)
        xresid_perm = x[seq] - U @ (U.T @ x[seq])
        prodb0 = yresid.T @ xresid
        prodb = yresid.T @ xresid_perm
        s2o = xresid @ xresid
        s2p = xresid_perm @ xresid_perm
        for m in range(Mc):
            yo = yresid[:, m] - (prodb0[m] * xresid / s2o if s2o > 0 else 0)
            yp = yresid[:, m] - (prodb[m] * xresid_perm / s2p if s2p > 0 else 0)
            tmp2 = np.sum(yp ** 2)
            tmp1 = np.sum(yo ** 2)
            if tmp2 < tmp1:
                pv[m] += 1
            elif tmp2 == tmp1:
                pv[m] += 0.5
    return (pv + 1) / (len(seqs) + 1)


# ---------------------------------------------------------------------------
# RPT
# ---------------------------------------------------------------------------

def rpt_group(n, K, rng):
    """sigma_0 = id, sigma_1..sigma_K: shuffle the indices, cut them into blocks of size
    K + 1 and rotate every block by k places. This is a cyclic group of order K + 1
    (the group construction of Wen, Wang and Wang, Algorithm 1, without its optional
    screening step, which does not affect validity; same construction as
    generatePermutations() in Guan's comparison code). Indices left after the last full
    block stay fixed."""
    L = K + 1
    sh = rng.permutation(n)
    nb = n // L
    blocks = sh[:nb * L].reshape(nb, L)
    sigmas = []
    for k in range(1, K + 1):
        s = np.arange(n)
        s[blocks] = np.roll(blocks, -k, axis=1)
        sigmas.append(s)
    return sigmas


def rpt_runs(d, K=19):
    """Theorem 2 of Wen, Wang and Wang needs p < n/2; the group needs at least one full
    block of K + 1 indices (otherwise every sigma_k is the identity)."""
    return 2 * d.p < d.n and d.n >= K + 1


def rpt_vectors(d, K, rng):
    """For each k: c_k = (I - H_{[X, X sigma_k]}) Z, so that
       a_k = |c_k' Y|  and  b_k = |c_k' Y[sigma_k]| = |g_k' Y| with g_k[sigma_k] = c_k."""
    sig = rpt_group(d.n, K, rng)
    C = np.empty((K, d.n))
    G = np.zeros((K, d.n))
    for k, s in enumerate(sig):
        QA = basis(np.column_stack([d.X, d.X[s]]))
        C[k] = resid(QA, d.Z)
        G[k, s] = C[k]
    return C, G


def rpt_pvalues(d, E, bs, K, rng):
    """Wen, Wang and Wang (2025), eq. (6) with T(x, y) = |<x, y>|:
       p = (1 + #{k : min_j a_j <= b_k}) / (K + 1)."""
    if not rpt_runs(d):
        return None
    C, G = rpt_vectors(d, K, rng)
    CE, GE = C @ E, G @ E
    CZ, GZ = C @ d.Z, G @ d.Z
    out = {}
    for b in bs:
        a = np.abs(CE + b * CZ[:, None])
        bb = np.abs(GE + b * GZ[:, None])
        amin = a.min(axis=0)
        tol = TIE * np.maximum(amin, bb.max(axis=0))
        cnt = np.sum(amin[None, :] <= bb + tol[None, :], axis=0)
        out[b] = (1 + cnt) / (K + 1)
    return out


def rpt_pvalues_fresh(d, E, bs, CG):
    """RPT with a NEW permutation group for every replication: column r of E uses the
    vectors CG[r] = (C, G) from rpt_vectors(). This is the test as defined (the group is
    random and drawn afresh for each data set), and it makes the replications independent."""
    out = {b: np.empty(E.shape[1]) for b in bs}
    for r in range(E.shape[1]):
        C, G = CG[r]
        e = E[:, r]
        ce, ge, cz, gz = C @ e, G @ e, C @ d.Z, G @ d.Z
        for b in bs:
            a = np.abs(ce + b * cz)
            c = np.abs(ge + b * gz)
            amin = a.min()
            tol = TIE * max(amin, c.max())
            out[b][r] = (1 + np.sum(amin <= c + tol)) / (C.shape[0] + 1)
    return out


# ---------------------------------------------------------------------------
# CPT
# ---------------------------------------------------------------------------

def shift_index(n, m):
    """Lei and Bickel's left_shift(): (m + 1) x n array; row i is the index vector of the
    i-th cyclic shift (row 0 = identity). Only the first (m + 1) floor(n / (m + 1))
    positions move; the remainder stays fixed."""
    q = n // (m + 1)
    tn = (m + 1) * q
    out = np.empty((m + 1, n), dtype=np.int64)
    base = np.arange(tn)
    for i in range(m + 1):
        out[i, :tn] = (base + i * q) % tn
        out[i, tn:] = np.arange(tn, n)
    return out


def cpt_columns(d):
    """[Z, basis of col(X) with the constant direction removed]. The intercept needs no
    constraint because eta' Pi_j 1 = eta' 1 for every j. If 1 lies in col(X) (an explicit
    intercept, or school dummies that add up to 1), the remaining p - 1 directions are
    those of the centred columns; otherwise all p columns are kept. Replacing X by another
    basis of the same space leaves the CPT constraints unchanged."""
    if has_intercept(d):
        Xs = basis(d.X - np.outer(np.ones(d.n), d.X.mean(axis=0)))
    else:
        Xs = d.Q
    return np.column_stack([d.Z, Xs])


def cpt_runs(d, m=19):
    """eta is the residual of one column regressed on m q - 1 others (q = p: Z plus the
    p - 1 non-intercept directions of X). The shifts move only the first
    t_n = (m + 1) floor(n / (m + 1)) rows, so the constraint matrix lives in R^{t_n} and eta
    exists when t_n >= m q. When m + 1 divides n this is n >= m q, i.e. n/p >= 1/alpha - 1,
    the condition in Lei and Bickel (2021), whose p counts the regressors other than the intercept."""
    return (m + 1) * (d.n // (m + 1)) >= m * cpt_columns(d).shape[1]


def cpt_eta(Xc, m):
    """solve_optim_eta(): regress the tested column of (Pi_0 - Pi_m) X on every other column of
    [(Pi_0 - Pi_m) X, ..., (Pi_{m-1} - Pi_m) X]; the normalised residual is eta and its norm is O*."""
    n = Xc.shape[0]
    S = shift_index(n, m)
    BX = np.concatenate([Xc[S[i]] - Xc[S[m]] for i in range(m)], axis=1)
    y = BX[:, 0]
    A = BX[:, 1:]
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    r = y - A @ coef
    O = float(np.linalg.norm(r))
    if O <= 1e-8 * float(np.linalg.norm(y)):
        raise ValueError("CPT: no eta exists for this design and ordering (O* is zero)")
    return r / O, O


def cpt_order_search(Xc, m, evals, rng):
    """Ordering search for CPT (stands in for the genetic algorithm in Lei and Bickel).
    Start from the best of 20 random orderings, then hill-climb: propose a swap of two rows
    (or a reversal of a short segment), keep it if O* increases. `evals` = total
    evaluations of O*, the same budget as the GA's popSize x rounds."""
    n = Xc.shape[0]
    best_o, best_O = None, -1.0
    trace = []
    for _ in range(min(20, evals)):
        o = rng.permutation(n)
        O = cpt_eta(Xc[o], m)[1]
        if O > best_O:
            best_o, best_O = o, O
    trace.append(best_O)
    used = min(20, evals)
    while used < evals:
        o = best_o.copy()
        i, j = rng.choice(n, 2, replace=False)
        if rng.random() < 0.5:
            o[i], o[j] = o[j], o[i]
        else:
            a, c = min(i, j), min(max(i, j), min(i, j) + 10)
            o[a:c + 1] = o[a:c + 1][::-1]
        O = cpt_eta(Xc[o], m)[1]
        used += 1
        if O > best_O:
            best_o, best_O = o, O
        trace.append(best_O)
    return best_o, best_O, trace


def cpt_matrix(d, order, m):
    """G ((m+1) x n) with stats_i = G_i' y = sum_j eta_j y[order[S_i[j]]]."""
    Xc = cpt_columns(d)[order]
    eta, O = cpt_eta(Xc, m)
    S = shift_index(d.n, m)
    G = np.zeros((m + 1, d.n))
    for i in range(m + 1):
        G[i, order[S[i]]] = eta
    return G, O


def cpt_pvalues_from_G(G, Z, E, bs):
    """p = #{i : T_i >= T_0} / (m + 1), T_i = |stat_i - median(stat)| (ties counted against us)."""
    m1 = G.shape[0]
    GE, GZ = G @ E, G @ Z
    out = {}
    for b in bs:
        S = GE + b * GZ[:, None]
        T = np.abs(S - np.median(S, axis=0))
        tol = TIE * np.max(T, axis=0)
        out[b] = np.sum(T >= T[0] - tol, axis=0) / m1
    return out


# ---------------------------------------------------------------------------
# dispatcher
# ---------------------------------------------------------------------------

TESTS = ["ols", "fl", "cpt", "rpt", "palmrt"]
LABEL = {"ols": "OLS $t$", "fl": "FL", "cpt": "CPT", "rpt": "RPT", "palmrt": "PALMRT"}


def why_not(name, d, m=19):
    if name == "palmrt" and not palmrt_runs(d):
        return f"needs $n > 2p$ ($n = {d.n}$, $2p = {2 * d.p}$)"
    if name == "rpt" and not rpt_runs(d):
        return f"needs $p < n/2$ ($p = {d.p}$, $n/2 = {d.n / 2:g}$)"
    if name == "cpt" and not cpt_runs(d, m):
        q = cpt_columns(d).shape[1]
        return f"needs $n \\ge {m}p$ ($n = {d.n}$, ${m}p = {m * q}$)"
    return ""
