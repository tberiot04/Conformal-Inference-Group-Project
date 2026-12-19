"""
star.py -- Project STAR, kindergarten, class level (real outcomes, no simulation).

One row = one class (teacher id), small or regular classes only (regular-with-aide
dropped), Z = 1 for a small class, X = one dummy per school (n = 234, p = 79).
Writes results/star_real.csv and results/star_data_info.json.

Sensitivity: 9 classes have a single pupil (every other class has at least 12); they look
like teacher-id coding artefacts. The analysis is repeated without them and written to
results/star_sens.csv.
"""
import json
import numpy as np
import pandas as pd
import tests as T
from common import rng_for, RESULTS

from common import ROOT
DATA = str(ROOT / "data" / "star.csv")
B_PERM, K = 4999, 19
OUTCOMES = [("girls", "share of girls", "null"), ("black", "share of Black pupils", "null"),
            ("freelunch", "share on free lunch", "null"), ("birthy", "mean birth year", "null"),
            ("n_pupils", "class size (pupils)", "known effect, $b<0$"),
            ("math", "mean math score", "effect of interest"),
            ("read", "mean reading score", "effect of interest")]


def load_classes():
    d = pd.read_csv(DATA)
    k = d[(d["gr"] == "K") & (d["cltype"].isin(["small", "reg"]))].copy()
    k["girl"] = np.where(k["sx"].isna(), np.nan, (k["sx"] == "F").astype(float))
    k["blk"] = np.where(k["eth"].isna(), np.nan, (k["eth"] == "B").astype(float))
    k["fl"] = np.where(k["ses"].isna(), np.nan, (k["ses"] == "F").astype(float))
    g = k.groupby("tch")
    assert g["sch"].nunique().max() == 1 and g["cltype"].nunique().max() == 1
    cls = pd.DataFrame({"sch": g["sch"].first(), "small": (g["cltype"].first() == "small").astype(int),
                        "n_pupils": g.size(), "math": g["math"].mean(), "read": g["read"].mean(),
                        "n_math": g["math"].count(), "n_read": g["read"].count(),
                        "girls": g["girl"].mean(), "black": g["blk"].mean(),
                        "freelunch": g["fl"].mean(), "birthy": g["birthy"].mean()}).reset_index()
    info = {"pupils_kindergarten": int((d["gr"] == "K").sum()), "pupils_small_regular": int(len(k)),
            "classes_small_regular": int(len(cls))}
    keep = (cls["n_math"] > 0) & (cls["n_read"] > 0)
    info["classes_dropped_no_score"] = int((~keep).sum())
    cls = cls[keep].reset_index(drop=True)
    info.update(classes=int(len(cls)), schools=int(cls["sch"].nunique()),
                small=int(cls["small"].sum()), regular=int((1 - cls["small"]).sum()),
                one_pupil_classes=int((cls["n_pupils"] == 1).sum()),
                smallest_other_class=int(cls.loc[cls["n_pupils"] > 1, "n_pupils"].min()))
    # the table note says free lunch is missing exactly for the one-pupil classes
    assert set(cls.index[cls["freelunch"].isna()]) == set(cls.index[cls["n_pupils"] == 1])
    return cls, info


def dummies(sch):
    s = np.sort(np.unique(sch))
    return (np.asarray(sch)[:, None] == s[None, :]).astype(float)


def analyse(cls, tag=()):
    rows = []
    for var, label, kind in OUTCOMES:
        y = cls[var].to_numpy(float)
        keep = ~np.isnan(y)
        X = dummies(cls.loc[keep, "sch"])
        Z = cls.loc[keep, "small"].to_numpy(float)
        d = T.Design(X, Z)
        Y = y[keep][:, None]
        row = {"outcome": var, "label": label, "kind": kind, "n": d.n, "p": d.p,
               "bhat": float(d.bhat(Y[:, 0])),
               "p_ols": float(T.ols_pvalues(d, Y, [0.0])[0.0][0]),
               "p_fl": float(T.fl_pvalues(d, Y, [0.0], B_PERM, rng_for("star-fl", var, *tag))[0.0][0]),
               "p_palmrt": float(T.palmrt_pvalues(d, Y, [0.0], B_PERM, rng_for("star-palmrt", var, *tag))[0.0][0]),
               "p_rpt": float(T.rpt_pvalues(d, Y, [0.0], K, rng_for("star-rpt", var, *tag))[0.0][0]),
               "p_cpt": np.nan, "cpt_reason": T.why_not("cpt", d)}
        rows.append(row)
        print(row, flush=True)
    return rows


def main():
    cls, info = load_classes()
    rows = analyse(cls)
    sens = analyse(cls[cls["n_pupils"] > 1].reset_index(drop=True), ("no-one-pupil",))
    pd.DataFrame(sens).to_csv(f"{RESULTS}/star_sens.csv", index=False)
    info["n"], info["p"] = rows[-1]["n"], rows[-1]["p"]
    info["cpt_reason"] = rows[-1]["cpt_reason"]
    pd.DataFrame(rows).to_csv(f"{RESULTS}/star_real.csv", index=False)
    with open(f"{RESULTS}/star_data_info.json", "w") as fh:
        json.dump(info, fh, indent=1)
    print(info)


if __name__ == "__main__":
    main()
