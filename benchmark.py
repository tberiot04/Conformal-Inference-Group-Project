"""
benchmark.py -- Simulation 2: the common benchmark for all four tests.

Design (Wen, Wang and Wang 2025, Section 8, with n = 100 and p swept):
    X = [1, W Sigma^{1/2}],  W n x (p - 1) i.i.d. N(0, 1),  Sigma_jk = 2^{-|j-k|}
    Z = X_{-1} beta^Z + e,   beta^Z_j = 1/sqrt(10) for j <= 10, 0 otherwise,  e ~ N(0, 1)
One design (X, Z) is drawn per value of p and then held fixed, as in a fixed-design analysis.

  python benchmark.py run        -> results/bench_cells.csv, results/bench_examples.csv
  python benchmark.py confirm    -> results/bench_confirm.csv (flagged size cells, 20,000 new reps)
"""
import sys
import time
import numpy as np
import pandas as pd
import tests as T
from common import rng_for, errors, calibrate_b, mc_se, binom_exceeds, RESULTS, ALPHA

N = 100
P_GRID = [5, 10, 20, 30, 40, 45, 50, 60, 80]
LAWS = ["gaussian", "t2", "cauchy", "lognormal"]
REPS, BLOCK, B, K, M = 2000, 500, 999, 19, 19
CPT_EVALS = 1000


def make_design(p):
    rng = rng_for("bench-design", p)
    q = p - 1
    idx = np.arange(q)
    L = np.linalg.cholesky(2.0 ** (-np.abs(idx[:, None] - idx[None, :])))
    W = rng.standard_normal((N, q)) @ L.T
    bz = np.zeros(q)
    bz[:min(10, q)] = 1 / np.sqrt(10)
    Z = W @ bz + rng.standard_normal(N)
    return T.Design(np.column_stack([np.ones(N), W]), Z)


def setup(p):
    d = make_design(p)
    b50 = calibrate_b(d.zz, d.df, 0.50)
    b80 = calibrate_b(d.zz, d.df, 0.80)
    G = None
    info = {"p": p, "n": N, "p_over_n": p / N, "df": d.df, "b50": b50, "b80": b80}
    if T.cpt_runs(d, M):
        order, O, _ = T.cpt_order_search(T.cpt_columns(d), M, CPT_EVALS, rng_for("bench-cpt-order", p))
        G, O = T.cpt_matrix(d, order, M)
        Or = T.cpt_matrix(d, rng_for("bench-cpt-rand", p).permutation(N), M)[1]
        info.update(cpt_O_search=O, cpt_O_random=Or)
    return d, G, info


def rpt_groups(d, p, reps, tag="rpt-group"):
    """One independent RPT permutation group per replication (design-only objects)."""
    if not T.rpt_runs(d):
        return None
    return [T.rpt_vectors(d, K, rng_for(tag, p, r)) for r in range(reps)]


def run_block(d, G, E, bs, tag, CG=None):
    """p-values of every test that can run, for one block of errors. CG: the RPT groups,
    one per column of E."""
    out = {"ols": T.ols_pvalues(d, E, bs)}
    out["fl"] = T.fl_pvalues(d, E, bs, B, rng_for("fl", *tag))
    out["palmrt"] = T.palmrt_pvalues(d, E, bs, B, rng_for("palmrt", *tag))
    out["rpt"] = T.rpt_pvalues_fresh(d, E, bs, CG) if CG is not None else None
    out["cpt"] = T.cpt_pvalues_from_G(G, d.Z, E, bs) if G is not None else None
    return out


def run():
    cells, examples, infos = [], [], []
    for p in P_GRID:
        t0 = time.time()
        d, G, info = setup(p)
        infos.append(info)
        bs = [0.0, info["b50"], info["b80"]]
        names = {0.0: "size", info["b50"]: "power50", info["b80"]: "power80"}
        groups = rpt_groups(d, p, REPS)      # shared across laws; each replication has its own group
        for law in LAWS:
            rej = {(t, b): 0 for t in T.TESTS for b in bs}
            for blk in range(REPS // BLOCK):
                E = errors(law, N, BLOCK, rng_for("bench-errors", p, law, blk))
                CG = groups[blk * BLOCK:(blk + 1) * BLOCK] if groups is not None else None
                pv = run_block(d, G, E, bs, (p, law, blk), CG)
                for t in T.TESTS:
                    if pv[t] is None:
                        continue
                    for b in bs:
                        rej[(t, b)] += int(np.sum(pv[t][b] <= ALPHA + 1e-12))
                if blk == 0:       # worked example: replication 1 of the cell
                    for b in bs:
                        y = b * d.Z + E[:, 0]
                        ex = {"p": p, "p_over_n": p / N, "law": law, "target": names[b], "b": b,
                              "bhat": float(d.bhat(y))}
                        for t in T.TESTS:
                            ex["p_" + t] = float(pv[t][b][0]) if pv[t] is not None else np.nan
                        examples.append(ex)
            for t in T.TESTS:
                for b in bs:
                    row = {"p": p, "n": N, "p_over_n": p / N, "df": d.df, "law": law, "test": t,
                           "target": names[b], "b": b, "reps": REPS}
                    why = T.why_not(t, d, M)
                    if why:
                        row.update(rate=np.nan, se=np.nan, count=np.nan, binom_p=np.nan,
                                   verdict="cannot run", reason=why)
                    else:
                        k = rej[(t, b)]
                        r = k / REPS
                        row.update(rate=r, se=mc_se(r, REPS), count=k, reason="")
                        if b == 0:
                            bp, ex_ = binom_exceeds(k, REPS)
                            row.update(binom_p=bp, verdict="exceeds" if ex_ else "controlled")
                        else:
                            row.update(binom_p=np.nan, verdict="")
                    cells.append(row)
        print(f"p = {p}: {time.time() - t0:.0f}s", flush=True)
    pd.DataFrame(cells).to_csv(f"{RESULTS}/bench_cells.csv", index=False)
    pd.DataFrame(examples).to_csv(f"{RESULTS}/bench_examples.csv", index=False)
    pd.DataFrame(infos).to_csv(f"{RESULTS}/bench_designs.csv", index=False)


def confirm(reps=20000):
    """Rule fixed before the run: every size cell flagged by the binomial test is re-run
    with 20,000 new replications, and the verdict reported is the test on the re-run."""
    cells = pd.read_csv(f"{RESULTS}/bench_cells.csv")
    flagged = cells[(cells.target == "size") & (cells.verdict == "exceeds")]
    rows = []
    for (p, law), g in flagged.groupby(["p", "law"]):
        d, G, info = setup(int(p))
        rej = {t: 0 for t in g.test}
        groups = rpt_groups(d, int(p), reps, "confirm-rpt-group") if "rpt" in rej else None
        for blk in range(reps // BLOCK):
            E = errors(law, N, BLOCK, rng_for("confirm-errors", p, law, blk))
            CG = groups[blk * BLOCK:(blk + 1) * BLOCK] if groups is not None else None
            pv = run_block(d, G, E, [0.0], ("confirm", p, law, blk), CG)
            for t in rej:
                rej[t] += int(np.sum(pv[t][0.0] <= ALPHA + 1e-12))
        for t, k in rej.items():
            bp, ex_ = binom_exceeds(k, reps)
            rows.append({"p": p, "law": law, "test": t, "rate": k / reps, "se": mc_se(k / reps, reps),
                         "count": k, "reps": reps, "binom_p": bp,
                         "verdict": "exceeds" if ex_ else "controlled"})
            print(rows[-1], flush=True)
    pd.DataFrame(rows, columns=["p", "law", "test", "rate", "se", "count", "reps", "binom_p", "verdict"]
                 ).to_csv(f"{RESULTS}/bench_confirm.csv", index=False)


if __name__ == "__main__":
    {"run": run, "confirm": confirm}[sys.argv[1]]()
