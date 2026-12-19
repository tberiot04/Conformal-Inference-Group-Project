"""
make_tables.py -- every LaTeX table in the simulation section, generated from the CSVs,
and tex/numbers.tex, which defines a macro for every number quoted in the prose.
No number in the tables or the text is typed by hand.
"""
import json
import numpy as np
import pandas as pd
import star as STAR

from common import ROOT
RES = str(ROOT / "results")
TAB = str(ROOT / "tex" / "tables")
NUMBERS = str(ROOT / "tex" / "numbers.tex")
import os
os.makedirs(TAB, exist_ok=True)
LAWS = [("gaussian", "Gauss."), ("t2", "$t_2$"), ("cauchy", "Cauchy"), ("lognormal", "Log-n.")]
LAWNAME = {"gaussian": "Gaussian", "t2": "$t_2$", "cauchy": "Cauchy", "lognormal": "log-normal"}
NAME = {"ols": "OLS $t$", "fl": "FL", "cpt": "CPT", "rpt": "RPT", "palmrt": "PALMRT"}

cells = pd.read_csv(f"{RES}/bench_cells.csv")
conf = pd.read_csv(f"{RES}/bench_confirm.csv")
ex = pd.read_csv(f"{RES}/bench_examples.csv")
des = pd.read_csv(f"{RES}/bench_designs.csv")
macros = {}


def put(k, v):
    macros[k] = v


def rd(x, d):
    """Round half up to d decimals (Python's float formatting rounds ties such as
    0.0615 = 123/2000 inconsistently; rates here are multiples of 0.0005, so ties are common)."""
    from decimal import Decimal, ROUND_HALF_UP
    return str(Decimal(repr(round(float(x), 12))).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP))


def f3(x):
    return f"{rd(x, 3)}"


def fp(x):
    """p-value for a table or a macro; the ensuremath wrapper works in text and in math mode."""
    return r"\ensuremath{<}0.001" if x < 0.001 else f"{rd(x, 3)}"


def sig(x):
    return "yes" if x <= 0.05 + 1e-12 else "no"


def pn(p):
    return f"{rd(p / 100, 2)}"


def write(name, s):
    with open(f"{TAB}/{name}.tex", "w") as fh:
        fh.write(s)


def cell(test, p, law, tg, col="rate"):
    return cells[(cells.test == test) & (cells.p == p) & (cells.law == law) & (cells.target == tg)][col].iloc[0]


def runs(test, p):
    return cell(test, p, "gaussian", "size", "verdict") != "cannot run"


def final_verdict(test, p, law):
    """Verdict after the pre-registered re-run of flagged cells."""
    c = conf[(conf.p == p) & (conf.law == law) & (conf.test == test)]
    if len(c):
        return c.verdict.iloc[0], True, c.rate.iloc[0], c.se.iloc[0]
    return cell(test, p, law, "size", "verdict"), False, None, None


# ---------------------------------------------------------------------------
# one results table per test
# ---------------------------------------------------------------------------
def test_table(test):
    head = [r"\begin{tabular}{l cccc l cc cccc}", r"\toprule",
            r" & \multicolumn{4}{c}{Size at $b = 0$} & & \multicolumn{2}{c}{Power at $b_{80}$} & "
            r"\multicolumn{4}{c}{One data set, Gaussian errors} \\",
            r"\cmidrule(lr){2-5}\cmidrule(lr){7-8}\cmidrule(lr){9-12}",
            r"$p/n$ & " + " & ".join(l for _, l in LAWS) +
            r" & Verdict & Gauss. & Log-n. & $\hat p$, $b{=}0$ & Sig. & $\hat p$, $b{=}b_{80}$ & Sig. \\",
            r"\midrule"]
    body, notes = [], []
    ps = sorted(cells.p.unique())
    i = 0
    while i < len(ps):
        p = ps[i]
        if not runs(test, p):
            j = i
            while j + 1 < len(ps) and not runs(test, ps[j + 1]):
                j += 1
            reason = cell(test, p, "gaussian", "size", "reason").split(" (")[0]
            rng_txt = pn(p) if j == i else f"{pn(p)} to {pn(ps[j])}"
            body.append(f"{rng_txt} & \\multicolumn{{11}}{{l}}{{cannot run: {reason}}} \\\\")
            i = j + 1
            continue
        cols, bad = [], []
        for law, _ in LAWS:
            v, rerun, rr, rse = final_verdict(test, p, law)
            mark = r"$^\dagger$" if rerun else ""
            if rerun:
                notes.append(f"$p/n = {pn(p)}$, {LAWNAME[law]}: {f3(rr)}, s.e.\\ {f3(rse)}, {v}")
            if v == "exceeds":
                bad.append(LAWNAME[law])
            cols.append(f3(cell(test, p, law, "size")) + mark)
        verdict = "controlled" if not bad else r"exceeds $\alpha$ (" + ", ".join(bad) + ")"
        pw = [f"{rd(cell(test, p, law, 'power80'), 2)} ({rd(cell('ols', p, law, 'power80'), 2)})"
              for law in ["gaussian", "lognormal"]]
        e0 = ex[(ex.p == p) & (ex.law == "gaussian") & (ex.target == "size")].iloc[0]["p_" + test]
        e1 = ex[(ex.p == p) & (ex.law == "gaussian") & (ex.target == "power80")].iloc[0]["p_" + test]
        body.append(f"{pn(p)} & " + " & ".join(cols) + f" & {verdict} & " + " & ".join(pw) +
                    f" & {fp(e0)} & {sig(e0)} & {fp(e1)} & {sig(e1)} \\\\")
        i += 1
    write(f"res_{test}", "\n".join(head + body + [r"\bottomrule", r"\end{tabular}"]) + "\n")
    write(f"res_{test}_note", ("Re-run with 20{,}000 replications: " + "; ".join(notes) + ".") if notes else "")


for t in ["fl", "cpt", "rpt", "palmrt"]:
    test_table(t)

# ---------------------------------------------------------------------------
# STAR
# ---------------------------------------------------------------------------
star = pd.read_csv(f"{RES}/star_real.csv", keep_default_na=False, na_values=[""])
info = json.load(open(f"{RES}/star_data_info.json"))
kind = {"null": "null", "known effect, $b<0$": "$b<0$", "effect of interest": "unknown"}
lines = [r"\begin{tabular}{l c r r cccc}", r"\toprule",
         r"Outcome & Truth & $n$ & $\hat b$ & $t$-test & FL & RPT & PALMRT \\", r"\midrule"]
for _, r in star.iterrows():
    cols = []
    for t in ["ols", "fl", "rpt", "palmrt"]:
        pv = r["p_" + t]
        cols.append(f"{fp(pv)} ({'sig.' if pv <= 0.05 + 1e-12 else 'n.s.'})")
    bh = f"${rd(r.bhat, 3)}$" if abs(r.bhat) < 1 else f"${rd(r.bhat, 2)}$"
    lines.append(f"{r.label} & {kind[r.kind]} & {int(r.n)} & {bh} & " + " & ".join(cols) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}"]
write("star_real", "\n".join(lines) + "\n")

# ---------------------------------------------------------------------------
# validation tables (appendix)
# ---------------------------------------------------------------------------
# Published Lei-Bickel values: averaged from power_CPT_expr.RData in the authors' repository
# (normal X, normal errors, n/p = 40, one tested coefficient) and cached in data/lb_published.csv.
LB_RDATA = ROOT.parent / "ext" / "CPT" / "data" / "power_CPT_expr.RData"
if LB_RDATA.exists():
    import pyreadr
    _p = list(pyreadr.read_r(str(LB_RDATA)).values())[0]
    _p = _p[(_p.Xdist == "normal") & (_p.epsdist == "normal") & (_p.ratio == 40) & (_p.ninds == 1)]
    _p.groupby(["methods", "signal"]).power.mean().reset_index().to_csv(ROOT / "data" / "lb_published.csv", index=False)
pub = pd.read_csv(ROOT / "data" / "lb_published.csv").set_index(["methods", "signal"]).power
lbraw = pd.read_csv(f"{RES}/val_lb_raw.csv")
lb = lbraw.groupby(["method", "signal"]).rate.agg(["mean", "std", "count"])
lb = pd.DataFrame({"rate": lb["mean"], "se": lb["std"] / np.sqrt(lb["count"])})   # SE across the 10 designs
ords = pd.read_csv(f"{RES}/val_lb_orders.csv")
lines = [r"\begin{tabular}{lcccccc}", r"\toprule",
         r" & \multicolumn{2}{c}{Signal 0 (size)} & \multicolumn{2}{c}{Signal 1} & \multicolumn{2}{c}{Signal 3} \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
         r"Test & ours & paper & ours & paper & ours & paper \\", r"\midrule"]
for lab, ours, theirs in [("OLS $t$", "ols", "t test"), ("FL", "fl", "FL test"),
                          ("CPT, searched order", "cpt", "CPT1"), ("CPT, random order", "cpt_random", "random CPT")]:
    c = []
    for s in [0, 1, 3]:
        r = lb.loc[(ours, s)]
        # Lei and Bickel's CPT_random_pow builds the signal before reordering X, so its
        # published power for the random order is not comparable; it is not shown.
        paper = "--" if ours == "cpt_random" else f"{rd(pub.loc[(theirs, float(s))], 3)}"
        c += [f"{rd(r.rate, 3)} ({rd(r.se, 3)})", paper]
    lines.append(f"{lab} & " + " & ".join(c) + r" \\")
lines.append(r"CPT2 (longer search) & & " + " & & ".join(f"{rd(pub.loc[('CPT2', float(s))], 3)}" for s in [0, 1, 3]) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}"]
write("val_lb", "\n".join(lines) + "\n")

vr = pd.read_csv(f"{RES}/val_rpt.csv")
published = {("t1", 0.01): "0.0048", ("t1", 0.005): "0.0028", ("t2", 0.01): "0.0020",
             ("t2", 0.005): "0.0012", ("gaussian", 0.01): "0.0001", ("gaussian", 0.005): "0.0000"}
lines = [r"\begin{tabular}{lcccc}", r"\toprule",
         r" & \multicolumn{2}{c}{$\alpha = 0.01$, $K = 99$} & \multicolumn{2}{c}{$\alpha = 0.005$, $K = 199$} \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}", r"Errors & ours & paper & ours & paper \\", r"\midrule"]
for law, lab in [("gaussian", "Gaussian"), ("t2", "$t_2$"), ("t1", "Cauchy ($t_1$)")]:
    c = []
    for a in [0.01, 0.005]:
        r = vr[(vr.law == law) & (vr.alpha == a)].iloc[0]
        k = int(round(r.rate * r.reps))
        ours = f"{rd(r.rate, 4)} ({rd(r.se, 4)})" if k >= 10 else f"{k} of {int(r.reps):,}".replace(",", "{,}")
        c += [ours, published[(law, a)]]
    lines.append(f"{lab} & " + " & ".join(c) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}"]
write("val_rpt", "\n".join(lines) + "\n")

vpraw = pd.read_csv(f"{RES}/val_palmrt_raw.csv")
vp = vpraw.groupby(["p", "law", "kind", "method"]).rate.agg(["mean", "std", "count"]).reset_index()
vp["rate"] = vp["mean"]; vp["se"] = vp["std"] / np.sqrt(vp["count"])
lines = [r"\begin{tabular}{rllcc}", r"\toprule", r"$p$ & Errors & Quantity & PALMRT & OLS $t$ \\", r"\midrule"]
for p in [5, 15]:
    for law, lab in [("gaussian", "Gaussian"), ("cauchy", "Cauchy")]:
        for k in ["size", "power (t-test 50%)"]:
            s = vp[(vp.p == p) & (vp.law == law) & (vp.kind == k)]
            if s.empty:
                continue
            a, o = s[s.method == "palmrt"].iloc[0], s[s.method == "ols"].iloc[0]
            lines.append(f"{p} & {lab} & {'size' if k == 'size' else 'power at $b_{50}$'} & "
                         f"{rd(a.rate, 3)} ({rd(a.se, 3)}) & {rd(o.rate, 3)} ({rd(o.se, 3)}) \\\\")
lines += [r"\bottomrule", r"\end{tabular}"]
write("val_palmrt", "\n".join(lines) + "\n")

uc = pd.read_csv(f"{RES}/unit_checks.csv")
rc = pd.read_csv(f"{RES}/recheck.csv")
lines = [r"\begin{tabular}{lcccc}", r"\toprule",
         r"Check & FL & CPT & RPT & PALMRT \\", r"\midrule"]
def g(df, chk, t):
    s = df[(df.check == chk) & (df.test == t)] if "check" in df else df[df.test == t]
    return "--" if s.empty else ("0" if s.max_abs_diff.max() == 0 else f"{s.max_abs_diff.max():.0e}")
lines.append(r"$p$-values unchanged when $X\gamma$ is added to $Y$ & " +
             " & ".join(g(uc, "invariance to X gamma", t) for t in ["fl", "cpt", "rpt", "palmrt"]) + r" \\")
lit = {"fl": "agrees with direct refit", "cpt": "agrees with independent CPT", "rpt": "agrees with direct projection",
       "palmrt": "agrees with Guan reference (PREGS)"}
def g2(t):
    s = uc[(uc.test.isin([t, t + "_fresh"])) & uc.check.str.startswith(lit[t])]
    assert not s.empty, t
    return "0" if s.max_abs_diff.max() == 0 else f"{s.max_abs_diff.max():.0e}"
lines.append(r"agreement with a literal implementation ($n = 60, 63$; $b \ne 0$ included) & " +
             " & ".join(g2(t) for t in ["fl", "cpt", "rpt", "palmrt"]) + r" \\")
lines.append(r"agreement on Simulation 2 designs where the test runs & " +
             " & ".join(g(rc, None, t) for t in ["fl", "cpt", "rpt", "palmrt"]) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}"]
write("checks", "\n".join(lines) + "\n")

# ---------------------------------------------------------------------------
# numbers quoted in the prose
# ---------------------------------------------------------------------------
size4 = cells[(cells.target == "size") & (cells.test != "ols") & (cells.verdict != "cannot run")]
put("nSizeCells", str(len(size4)))
put("nFlagged", str(int((conf.test != "ols").sum())))
put("nExceedFinal", str(int((conf[conf.test != "ols"].verdict == "exceeds").sum())))
put("nOLSExceed", str(int((conf[conf.test == "ols"].verdict == "exceeds").sum())))
put("olsExceedMax", f3(conf[(conf.test == "ols") & (conf.verdict == "exceeds")].rate.max()))
fl = cells[(cells.test == "fl")]
put("flSizeMin", f3(fl[fl.target == "size"].rate.min())); put("flSizeMax", f3(fl[fl.target == "size"].rate.max()))
g80 = fl[(fl.target == "power80") & (fl.law == "gaussian")].rate
put("flPowMin", f"{rd(g80.min(), 2)}"); put("flPowMax", f"{rd(g80.max(), 2)}")
put("flExEighty", fp(ex[(ex.p == 80) & (ex.law == "gaussian") & (ex.target == "power80")].p_fl.iloc[0]))
_fo = fl[fl.target == "power80"].merge(cells[(cells.test == "ols") & (cells.target == "power80")],
                                       on=["p", "law"], suffixes=("_fl", "_ols"), validate="one_to_one")
assert len(_fo) == len(fl[fl.target == "power80"])
put("flMaxDiffOLS", f"{rd(np.max(np.abs(_fo.rate_fl - _fo.rate_ols)), 2)}")
_flr = conf[conf.test == "fl"]
put("flRerunMin", f3(_flr.rate.min())); put("flRerunMax", f3(_flr.rate.max()))
for law, tag in [("gaussian", "G"), ("t2", "T"), ("cauchy", "C"), ("lognormal", "L")]:
    put(f"cptSize{tag}", f3(cell("cpt", 5, law, "size")))
    put(f"cptPow{tag}", f"{rd(cell('cpt', 5, law, 'power80'), 2)}")
    put(f"olsPowFive{tag}", f"{rd(cell('ols', 5, law, 'power80'), 2)}")
cs = cells[(cells.test == "cpt") & (cells.target == "size") & cells.rate.notna()].rate
put("cptSizeMin", f3(cs.min())); put("cptSizeMax", f3(cs.max()))
d5 = des[des.p == 5].iloc[0]
put("cptOsearch", f"{rd(d5.cpt_O_search, 2)}"); put("cptOrandom", f"{rd(d5.cpt_O_random, 2)}")
put("cptExZero", fp(ex[(ex.p == 5) & (ex.law == "gaussian") & (ex.target == "size")].p_cpt.iloc[0]))
put("cptExEighty", fp(ex[(ex.p == 5) & (ex.law == "gaussian") & (ex.target == "power80")].p_cpt.iloc[0]))
put("olsExFiveEighty", fp(ex[(ex.p == 5) & (ex.law == "gaussian") & (ex.target == "power80")].p_ols.iloc[0]))
words = {5: "Five", 10: "Ten", 20: "Twenty", 30: "Thirty", 40: "Forty", 45: "FortyFive"}
for p, w in words.items():
    for t in ["rpt", "palmrt"]:
        put(f"{t}SizeG{w}", f3(cell(t, p, "gaussian", "size")))
        put(f"{t}PowG{w}", f"{rd(cell(t, p, 'gaussian', 'power80'), 2)}")
        put(f"{t}PowL{w}", f"{rd(cell(t, p, 'lognormal', 'power80'), 2)}")
        put(f"{t}Ex{w}", fp(ex[(ex.p == p) & (ex.law == "gaussian") & (ex.target == "power80")]["p_" + t].iloc[0]))
    put(f"olsPowG{w}", f"{rd(cell('ols', p, 'gaussian', 'power80'), 2)}")
for t in ["rpt", "palmrt"]:
    put(f"{t}SizeMax", f3(cells[(cells.test == t) & (cells.target == "size")].rate.max()))
rz = cells[(cells.test == "rpt") & (cells.target == "size") & (cells.p >= 30) & cells.rate.notna()]
put("rptLateMaxCount", {0: "zero", 1: "one", 2: "two", 3: "three"}[int(rz["count"].max())])
from scipy import stats as _st
kcrit = next(k for k in range(2001) if _st.binom.sf(k - 1, 2000, 0.05) < 0.05)
put("flagPowerSixty", f"{rd(100 * _st.binom.sf(kcrit - 1, 2000, 0.06), 0)}")
assert int((conf[conf.test != "ols"].verdict == "exceeds").sum()) == 0   # the text says "none"
ob = cells[(cells.test == "ols") & (cells.target == "power80") & (cells.law == "gaussian")].rate
put("olsPowMin", f"{rd(ob.min(), 2)}"); put("olsPowMax", f"{rd(ob.max(), 2)}")
# validation
for (m, s), r in lb.iterrows():
    put("lb" + m.replace("_", "").upper() + ["Zero", "One", "Two", "Three", "Four", "Five"][int(s)], f3(r.rate))
for m, tag in [("FL test", "FL"), ("t test", "OLS"), ("CPT1", "CPTOne"), ("CPT2", "CPTTwo")]:
    for s, w in [(0, "Zero"), (1, "One"), (3, "Three")]:
        put(f"pub{tag}{w}", f3(pub.loc[(m, float(s))]))
for law, tag in [("t1", "TOne"), ("t2", "TTwo"), ("gaussian", "G")]:
    for a, at in [(0.01, "One"), (0.005, "Half")]:
        put(f"rptVal{tag}{at}", f"{rd(vr[(vr.law == law) & (vr.alpha == a)].rate.iloc[0], 4)}")
for p, w in [(5, "Five"), (15, "Fifteen")]:
    for law, lt in [("gaussian", "G"), ("cauchy", "C")]:
        put(f"palVal{w}{lt}", f3(vp[(vp.p == p) & (vp.law == law) & (vp.kind == "size") & (vp.method == "palmrt")].rate.iloc[0]))
    put(f"palValPow{w}", f3(vp[(vp.p == p) & (vp.kind != "size") & (vp.method == "palmrt")].rate.iloc[0]))
    put(f"palValPowOLS{w}", f3(vp[(vp.p == p) & (vp.kind != "size") & (vp.method == "ols")].rate.iloc[0]))
# STAR
for _, r in star.iterrows():
    tag = {"girls": "Girls", "black": "Black", "freelunch": "Lunch", "birthy": "Birth",
           "n_pupils": "Size", "math": "Math", "read": "Read"}[r.outcome]
    put(f"star{tag}Bhat", f"{rd(r.bhat, 2)}")
    for t in ["ols", "fl", "rpt", "palmrt"]:
        put(f"star{tag}{t.upper()}", fp(r["p_" + t]))
put("starFreeLunchN", str(int(star[star.outcome == "freelunch"].n.iloc[0])))
put("starN", str(int(star[star.outcome == "math"].n.iloc[0])))
put("starP", str(int(star[star.outcome == "math"].p.iloc[0])))
put("starPN", f"{rd(star[star.outcome == 'math'].p.iloc[0] / star[star.outcome == 'math'].n.iloc[0], 2)}")
put("starNineteenP", f"{19 * int(star[star.outcome == 'math'].p.iloc[0]):,}".replace(",", "{,}"))
for k in ["schools", "small", "regular", "one_pupil_classes", "classes_dropped_no_score", "pupils_small_regular"]:
    put("star" + "".join(w.capitalize() for w in k.split("_")), f"{info[k]:,}".replace(",", "{,}"))
assert int(star[star.outcome == "math"].n.iloc[0]) - int(star[star.outcome == "freelunch"].n.iloc[0]) == info["one_pupil_classes"]
put("starSmallestOther", str(info["smallest_other_class"]))
sens = pd.read_csv(f"{RES}/star_sens.csv", keep_default_na=False, na_values=[""])
for _, r in sens.iterrows():
    tag = {"girls": "Girls", "black": "Black", "freelunch": "Lunch", "birthy": "Birth",
           "n_pupils": "Size", "math": "Math", "read": "Read"}[r.outcome]
    put(f"sens{tag}Bhat", f"{rd(r.bhat, 2)}")
    for t in ["ols", "fl", "rpt", "palmrt"]:
        put(f"sens{tag}{t.upper()}", fp(r["p_" + t]))
_m = star.merge(sens, on="outcome", suffixes=("", "_s"), validate="one_to_one")
_flips = sum(int(((_m["p_" + t] <= 0.05 + 1e-12) != (_m["p_" + t + "_s"] <= 0.05 + 1e-12)).sum())
             for t in ["ols", "fl", "rpt", "palmrt"])
put("starSensFlips", str(_flips))
assert _flips == 0, "the STAR text says no verdict changes without the one-pupil classes"
put("sensN", str(int(sens[sens.outcome == "math"].n.iloc[0])))
cls, _ = STAR.load_classes()
med = cls.groupby("small").n_pupils.median()
put("starMedSmall", f"{rd(med[1], 0)}"); put("starMedRegular", f"{rd(med[0], 0)}")

with open(NUMBERS, "w") as fh:
    for k, v in macros.items():
        assert k.isalpha(), k
        fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
print(f"tables and {len(macros)} macros written")

# design table for the simulation-design section
lines = [r"\begin{tabular}{rrrrcccc}", r"\toprule",
         r"$p$ & $p/n$ & $n - p - 1$ & $b_{80}$ & FL & CPT & RPT & PALMRT \\", r"\midrule"]
for _, r in des.iterrows():
    marks = [r"\checkmark" if runs(t, r.p) else "--" for t in ["fl", "cpt", "rpt", "palmrt"]]
    lines.append(f"{int(r.p)} & {pn(r.p)} & {int(r.df)} & {rd(r.b80, 3)} & " + " & ".join(marks) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}"]
write("designs", "\n".join(lines) + "\n")


# exact t-test power at signal 3 in our Lei-Bickel designs, and CPT's power loss at p = 5
from common import rng_for, calibrate_b, ols_power
import tests as TT
ex3 = []
for sd in range(10):
    rr = rng_for("lb-design", sd)
    Xall = rr.standard_normal((1000, 25))
    dd = TT.Design(np.column_stack([np.ones(1000), Xall[:, 1:]]), Xall[:, 0])
    ex3.append(ols_power(3 * calibrate_b(dd.zz, dd.df, 0.20), dd.zz, dd.df))
loss = [1 - cell("cpt", 5, law, "power80") / cell("ols", 5, law, "power80") for law in ["gaussian", "lognormal"]]
more2 = {"lbExactThree": f"{rd(np.mean(ex3), 3)}", "cptLossMin": f"{rd(100 * min(loss), 0)}", "cptLossMax": f"{rd(100 * max(loss), 0)}"}
with open(NUMBERS, "a") as fh:
    for k, v in more2.items():
        fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
