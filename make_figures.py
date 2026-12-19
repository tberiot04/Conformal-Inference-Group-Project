"""make_figures.py -- figures for the simulation section (matplotlib, PDF)."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import ROOT
RES = str(ROOT / "results")
OUT = str(ROOT / "tex" / "figures")
import os
os.makedirs(OUT, exist_ok=True)

# fixed colour per test in every figure (validated categorical palette, slots 1-4);
# OLS is the benchmark and is drawn in neutral grey
STYLE = {
    "fl":     dict(color="#257de0", marker="o", label="FL"),
    "cpt":    dict(color="#f47230", marker="s", label="CPT"),
    "rpt":    dict(color="#00b894", marker="^", label="RPT"),
    "palmrt": dict(color="#f2a600", marker="D", label="PALMRT"),
    "ols":    dict(color="#9a9a9a", marker="", label="$t$-test (benchmark)"),
}
ORDER = ["ols", "fl", "cpt", "rpt", "palmrt"]

plt.rcParams.update({
    "font.family": "serif", "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
    "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#888888", "axes.linewidth": 0.6,
    "xtick.color": "#555555", "ytick.color": "#555555",
    "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
})

cells = pd.read_csv(f"{RES}/bench_cells.csv")


def summary():
    """Left: largest size over the four error laws. Right: power at b80, Gaussian errors."""
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.3))
    for ax, target in zip(axes, ["size", "power80"]):
        sub = cells[cells.target == target]
        for t in ORDER:
            s = sub[(sub.test == t) & sub.rate.notna()]
            if s.empty:
                continue
            if target == "size":
                s = s.loc[s.groupby("p").rate.idxmax()].sort_values("p_over_n")
            else:
                s = s[s.law == "gaussian"].sort_values("p_over_n")
            st = STYLE[t]
            if t == "ols":
                ax.plot(s.p_over_n, s.rate, color=st["color"], lw=1.2, ls="-", label=st["label"], zorder=2)
            else:
                ax.errorbar(s.p_over_n, s.rate, yerr=1.96 * s.se, color=st["color"], marker=st["marker"], ms=4.5,
                            lw=1.6, capsize=2, elinewidth=0.9, label=st["label"], zorder=3,
                            markeredgecolor="white", markeredgewidth=0.6)
        ax.axhline(0.05, color="#333333", ls="--", lw=0.8, zorder=1)
        ax.axvline(0.5, color="#bbbbbb", lw=0.8, ls=":", zorder=0)
        ax.set_xlim(0, 0.85)
        ax.grid(True, axis="y")
        ax.set_xlabel("$p/n$")
    axes[0].set_ylim(-0.003, 0.075)
    axes[0].set_ylabel("rejection rate")
    axes[0].set_title("Size: largest over the four error laws")
    axes[1].set_ylim(-0.02, 1.0)
    axes[1].set_title("Power at $b_{80}$, Gaussian errors")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout()
    fig.savefig(f"{OUT}/summary.pdf", bbox_inches="tight")
    plt.close(fig)


summary()
print("figure written")
