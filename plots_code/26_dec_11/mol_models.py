"""Dec 11 slides: every model on four per-molecule tests (slide-size version of the paper's Figure 3e).

One panel per test: CTCF footprint (footprinted − open reads, per held-out cell line), X inactivation H3K4me3 and
H3K27me3 (active − inactive copy, per unseen female cell line), CpG flip (CTCF with the CpGs around a bound motif
methylated − as read, per held-out cell line). Each marker: one model's median effect in one cell line. Filled: the
test passes (expected sign and Wilcoxon p < 0.01; for CTCF and CpG flips in every seed); hollow: it fails. Green side
of 0: the expected sign; 0 is H0.

Data: reports/figures/paper_figs/data/fig3_models.tsv (paper_figs/fig23_data.py).

    python plots_code/26_dec_11/mol_models.py  ->  plots/26_dec_11/mol_models.{png,pdf}
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "paper_figs"))
import style  # noqa: E402

style.apply()
import matplotlib  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

DATA = "reports/figures/paper_figs/data/fig3_models.tsv"
OUT = "plots/26_dec_11"
MODELS = ["R1a-S", "Pair-S", "R1a+F-S", "DEV4NF", "MLP-S", "Rules-S"]
CELLS = ["HCT116_200U", "MCF_7_200U"]
XCELLS = ["HG008_3E4", "GM25455_LCL", "HEK293T_200U"]
TESTS = [("ctcf", CELLS, +1, "CTCF footprint", "footprinted − open"),
         ("xi_h3k4me3", XCELLS, +1, "X inact.: H3K4me3", "active − inactive copy"),
         ("xi_h3k27me3", XCELLS, -1, "X inact.: H3K27me3", "active − inactive copy"),
         ("cpg_ctcf", CELLS, -1, "CpG flip: CTCF", "methylated − as read")]
COL = dict(style.MODEL_COL, **{"R1a+F-S": "#5e5e5e"})

matplotlib.rcParams.update({"font.size": 13, "axes.labelsize": 12, "xtick.labelsize": 11, "ytick.labelsize": 13,
                            "legend.fontsize": 12, "axes.linewidth": 1.0, "xtick.major.width": 1.0,
                            "ytick.major.width": 1.0, "xtick.major.size": 4, "ytick.major.size": 4})


def main():
    mt = pd.read_csv(DATA, sep="\t")
    fig, axes = plt.subplots(1, len(TESTS), figsize=(10, 4.6), sharey=True, gridspec_kw={"wspace": 0.1})
    n = len(MODELS)
    for ax, (test, samples, sign, name, xlabel) in zip(axes, TESTS):
        t = mt[mt.test == test]
        lo, hi = min(t.effect.min(), 0), max(t.effect.max(), 0)
        pad = 0.15 * (hi - lo)
        lo, hi = lo - pad, hi + pad
        ax.axvspan(*((0, hi) if sign > 0 else (lo, 0)), color=style.EXPECT_FILL, lw=0, zorder=0)
        ax.axvline(0, color="0.3", lw=1.0, zorder=1)
        for j, m in enumerate(MODELS):
            ax.axhline(j, color="0.9", lw=0.8, zorder=0)
            for s_i, s in enumerate(samples):
                r = t[(t.model == m) & (t["sample"] == s)]
                if r.empty:
                    continue
                r = r.iloc[0]
                y = j + (s_i - (len(samples) - 1) / 2) * 0.22
                ax.scatter([r.effect], [y], s=48, marker=style.MODEL_MARK[m], lw=1.3, zorder=3, color=COL[m],
                           facecolor=COL[m] if r.passes else "white")
        ax.set_xlim(lo, hi)
        ax.set_title(name, fontsize=13)
        ax.set_xlabel(xlabel)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    axes[0].set_yticks(range(n))
    axes[0].set_yticklabels([style.MODEL_NAME[m] for m in MODELS])
    axes[0].get_yticklabels()[0].set_fontweight("bold")
    axes[0].set_ylim(n - 0.3, -0.6)
    handles = [Line2D([], [], ls="", marker="o", ms=8, mew=1.3, color="k", label="passes"),
               Line2D([], [], ls="", marker="o", ms=8, mew=1.3, color="k", mfc="white", label="fails"),
               plt.Rectangle((0, 0), 1, 1, color=style.EXPECT_FILL, label="expected sign")]
    fig.legend(handles=handles, loc="lower left", ncol=3, bbox_to_anchor=(0.12, 0.0), handletextpad=0.4,
               columnspacing=1.6)
    fig.text(0.99, 0.025, "one marker per cell line (2 held-out or 3 unseen female lines); 0 = H0",
             ha="right", va="bottom", fontsize=10.5, color="#666666")
    fig.subplots_adjust(left=0.14, right=0.985, top=0.9, bottom=0.25)
    os.makedirs(OUT, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"mol_models.{ext}"), dpi=300)
    print("wrote", os.path.join(OUT, "mol_models.png"))


if __name__ == "__main__":
    main()
