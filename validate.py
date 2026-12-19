"""
validate.py -- Simulation 1: each test checked against a setting from its own paper.

  python validate.py lb       Lei and Bickel (2021) cell: OLS t, FL, CPT    -> results/val_lb.csv
  python validate.py rpt      Wen, Wang and Wang (2025) Table 2 row          -> results/val_rpt.csv
  python validate.py palmrt   Guan (2024) setting                            -> results/val_palmrt.csv
  python validate.py aggregate  rebuild val_lb.csv and val_palmrt.csv from the raw per-design files
"""
import sys
import time
import numpy as np
import pandas as pd
import tests as T
from common import rng_for, errors, calibrate_b, mc_se, RESULTS



def aggregate(df, keys):
    """Average the per-design rates. se = between-design standard error (std / sqrt(#designs)),
    the right one because the designs are random; se_pooled_binomial ignores that and is
    kept only for reference."""
    agg = df.groupby(keys).agg(rate=("rate", "mean"), reps=("reps", "sum"), designs=("rate", "size"),
                               design_sd=("rate", "std"), design_min=("rate", "min"),
                               design_max=("rate", "max")).reset_index()
    agg["se"] = agg.design_sd / np.sqrt(agg.designs)
    agg["se_pooled_binomial"] = [mc_se(r, R) for r, R in zip(agg.rate, agg.reps)]
    return agg


def reaggregate():
    """Rebuild val_lb.csv and val_palmrt.csv from the raw per-design files."""
    aggregate(pd.read_csv(f"{RESULTS}/val_lb_raw.csv"), ["method", "signal"]).to_csv(f"{RESULTS}/val_lb.csv", index=False)
    aggregate(pd.read_csv(f"{RESULTS}/val_palmrt_raw.csv"), ["p", "law", "kind", "method"]).to_csv(
        f"{RESULTS}/val_palmrt.csv", index=False)

def lei_bickel(n_designs=10, reps=2000, B=999, evals=1000):
    """n = 1000, n/p = 40, X normal (25 columns, the first is tested), normal errors.
    Signal k = k * b20, where b20 gives the t-test 20% power (their benchmark)."""
    n, ncol, m = 1000, 25, 19
    signals = [0, 1, 2, 3, 4, 5]
    rows, orders = [], []
    for s in range(n_designs):
        t0 = time.time()
        rng = rng_for("lb-design", s)
        Xall = rng.standard_normal((n, ncol))
        Z = Xall[:, 0]
        X = np.column_stack([np.ones(n), Xall[:, 1:]])
        d = T.Design(X, Z)
        b20 = calibrate_b(d.zz, d.df, 0.20)
        bs = [k * b20 for k in signals]
        E = errors("gaussian", n, reps, rng_for("lb-errors", s))
        res = {"ols": T.ols_pvalues(d, E, bs)}
        res["fl"] = T.fl_pvalues(d, E, bs, B, rng_for("lb-fl", s))
        # CPT: random ordering (reference row "random CPT") and searched ordering
        Xc = T.cpt_columns(d)
        rnd = rng_for("lb-cpt-random", s).permutation(n)
        G, O_rand = T.cpt_matrix(d, rnd, m)
        res["cpt_random"] = T.cpt_pvalues_from_G(G, Z, E, bs)
        order, O_best, trace = T.cpt_order_search(Xc, m, evals, rng_for("lb-cpt-search", s))
        G, O_srch = T.cpt_matrix(d, order, m)
        res["cpt"] = T.cpt_pvalues_from_G(G, Z, E, bs)
        orders.append({"design": s, "O_random": O_rand, "O_search": O_srch, "evals": evals})
        for meth, pv in res.items():
            for k, b in zip(signals, bs):
                r = float(np.mean(pv[b] <= 0.05 + 1e-12))
                rows.append({"design": s, "method": meth, "signal": k, "b": b, "rate": r,
                             "reps": reps})
        print(f"design {s}: {time.time() - t0:.0f}s  O* random {O_rand:.3f} search {O_srch:.3f}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(f"{RESULTS}/val_lb_raw.csv", index=False)
    pd.DataFrame(orders).to_csv(f"{RESULTS}/val_lb_orders.csv", index=False)
    agg = aggregate(df, ["method", "signal"])
    agg.to_csv(f"{RESULTS}/val_lb.csv", index=False)
    print(agg.pivot(index="method", columns="signal", values="rate").round(3))


def wen_rpt(reps=20000, block=2000):
    """Table 2 row (n, p) = (600, 100), Gaussian design X = W Sigma^{1/2}, Sigma_jk = 2^{-|j-k|},
    Z = X beta^Z + e (first 10 entries of beta^Z = 1/sqrt(10)), no intercept; as in Section 8.1 of
    the paper, e and eps have i.i.d. components from the same law (N(0,1), t1 or t2).
    The paper's rule K + 1 = ceil(1/alpha) gives K = 99 for alpha = 0.01 and K = 199 for 0.005.
    A new X and new permutation groups are drawn for every block of 2,000 replications; the
    standard error is computed from the variation between the 10 independent blocks."""
    n, p = 600, 100
    idx = np.arange(p)
    L = np.linalg.cholesky(2.0 ** (-np.abs(idx[:, None] - idx[None, :])))
    bz = np.zeros(p); bz[:10] = 1 / np.sqrt(10)
    rows = []
    for law in ["gaussian", "t1", "t2"]:
        t0 = time.time()
        per = {0.01: [], 0.005: []}
        for blk in range(reps // block):
            rng = rng_for("rpt-design", law, blk)
            X = rng.standard_normal((n, p)) @ L.T
            Z = X @ bz + errors(law, n, 1, rng)[:, 0]
            d = T.Design(X, Z)
            E = errors(law, n, block, rng_for("rpt-errors", law, blk))
            for a, K in [(0.01, 99), (0.005, 199)]:
                pv = T.rpt_pvalues(d, E, [0.0], K, rng_for("rpt-group", law, blk, K))[0.0]
                per[a].append(float(np.mean(pv <= a + 1e-12)))
        for a, K in [(0.01, 99), (0.005, 199)]:
            r = float(np.mean(per[a]))
            rows.append({"law": law, "alpha": a, "K": K, "rate": r,
                         "se": float(np.std(per[a], ddof=1) / np.sqrt(len(per[a]))),
                         "se_binomial": mc_se(r, reps), "reps": reps, "blocks": len(per[a])})
        print(law, rows[-2:], f"{time.time() - t0:.0f}s", flush=True)
    pd.DataFrame(rows).to_csv(f"{RESULTS}/val_rpt.csv", index=False)


def guan_palmrt(n_designs=10, reps=2000, B=2000):
    """Guan's 'Gaussian' design (dataGen.R): x and the nuisance columns i.i.d. N(0,1), scaled to
    unit norm, last nuisance column = 1. n = 100, p in {5, 15} (intercept included).
    Size under Gaussian and Cauchy errors; power at the b giving the t-test 50% power."""
    n = 100
    rows = []
    for p in [5, 15]:
        for law in ["gaussian", "cauchy"]:
            t0 = time.time()
            for s in range(n_designs):
                rng = rng_for("palmrt-design", p, s)
                xZ = rng.standard_normal((n, p + 1))
                xZ /= np.linalg.norm(xZ, axis=0)
                x = xZ[:, 0]
                Zn = xZ[:, 1:].copy(); Zn[:, -1] = 1.0
                d = T.Design(Zn, x)
                b50 = 0.0 if law != "gaussian" else T_cal(d)
                bs = [0.0] + ([b50] if law == "gaussian" else [])
                E = errors(law, n, reps, rng_for("palmrt-errors", p, law, s))
                pv = T.palmrt_pvalues(d, E, bs, B, rng_for("palmrt-perms", p, law, s))
                po = T.ols_pvalues(d, E, bs)
                for b in bs:
                    for meth, q in [("palmrt", pv[b]), ("ols", po[b])]:
                        rows.append({"p": p, "law": law, "design": s, "b": b,
                                     "kind": "size" if b == 0 else "power (t-test 50%)",
                                     "method": meth, "rate": float(np.mean(q <= 0.05 + 1e-12)),
                                     "reps": reps})
            print(p, law, f"{time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(f"{RESULTS}/val_palmrt_raw.csv", index=False)
    agg = aggregate(df, ["p", "law", "kind", "method"])
    agg.to_csv(f"{RESULTS}/val_palmrt.csv", index=False)
    print(agg)


def T_cal(d):
    return calibrate_b(d.zz, d.df, 0.50)


if __name__ == "__main__":
    {"lb": lei_bickel, "rpt": wen_rpt, "palmrt": guan_palmrt, "aggregate": reaggregate}[sys.argv[1]]()
