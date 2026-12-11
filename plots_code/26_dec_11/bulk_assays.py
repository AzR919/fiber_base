"""Dec 11 slides: bulk accuracy per assay on the sealed test (slide-size version of the paper's Figure 2).

Own-track Pearson r of each model's averaged predictions with the ENCODE track of HCT116 (top) and MCF-7 (bottom) on
chr19, per assay, and in the last column the mean over the 8 assays (taken per seed, then averaged; no ceiling).
Markers: mean over seeds; bars: one standard deviation over seeds. Grey bars: the replicate ceiling of each track.

Data: reports/figures/paper_figs/data/fig2_bulk.tsv (plots_code/paper_figs/fig23_data.py).

    python plots_code/26_dec_11/bulk_assays.py  ->  plots/26_dec_11/bulk_assays.{png,pdf}
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "paper_figs"))
import style  # noqa: E402

style.apply()
import matplotlib  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

DATA = "reports/figures/paper_figs/data/fig2_bulk.tsv"
OUT = "plots/26_dec_11"
CELLS = ["HCT116_200U", "MCF_7_200U"]
MODELS = ["R1a-S", "Pair-S", "R1a+F-S", "DEV4NF", "MLP-S", "Rules-S"]
COLS = style.ASSAYS + ["mean"]   # the 'mean' rows of the data: per-seed mean over the 8 assays
COL_NAME = {**style.ASSAY_NAME, "mean": "Mean"}

matplotlib.rcParams.update({"font.size": 13, "axes.labelsize": 13, "xtick.labelsize": 12, "ytick.labelsize": 11,
                            "legend.fontsize": 12, "axes.linewidth": 1.0, "xtick.major.width": 1.0,
                            "ytick.major.width": 1.0, "xtick.major.size": 4, "ytick.major.size": 4})


def table():
    t = pd.read_csv(DATA, sep="\t")
    t["cell"] = t.test.str.replace("own_", "", regex=False)
    own = t[t.test.str.startswith("own_")]
    r = own[own.readout == "r"].set_index(["model", "cell", "assay"])
    fr = own[own.readout == "frac_ceiling"].set_index(["model", "cell", "assay"])
    ceil = (r["mean"] / fr["mean"]).groupby(["cell", "assay"]).median()
    return r, ceil


def panel(ax, r, ceil, cell):
    n = len(MODELS)
    off = (np.arange(n) - (n - 1) / 2) * 0.12
    for i, a in enumerate(COLS):
        if a == "mean":
            ax.axvspan(i - 0.5, i + 0.5, color="#f3f3f3", lw=0, zorder=0)
        else:
            ax.plot([i - 0.4, i + 0.4], [ceil[(cell, a)]] * 2, color="0.6", lw=3, solid_capstyle="butt", zorder=1)
        for j, m in enumerate(MODELS):
            v = r.loc[(m, cell, a)]
            x = i + off[j]
            sd = v["std"] if v["size"] > 1 else 0
            if sd > 0:
                ax.plot([x, x], [v["mean"] - sd, v["mean"] + sd], color=style.MODEL_COL[m], lw=1.0, zorder=2)
            ax.scatter([x], [v["mean"]], s=34, marker=style.MODEL_MARK[m], color=style.MODEL_COL[m],
                       edgecolor="white" if m == "R1a-S" else style.MODEL_COL[m], linewidth=0.4, zorder=3)
    for i in range(1, len(COLS)):
        ax.axvline(i - 0.5, color="0.55" if COLS[i] == "mean" else "0.9", lw=1.0 if COLS[i] == "mean" else 0.8,
                   zorder=0)
    ax.set_xlim(-0.55, len(COLS) - 0.45)
    ax.set_ylim(-0.08, 1.0)
    ax.axhline(0, color="0.4", lw=0.8, zorder=0)
    ax.tick_params(axis="x", length=0)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.yaxis.grid(True, color="#f0f0f0", lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.set_ylabel(style.CELL_NAME[cell], color=style.CELL[cell], fontweight="bold")


def main():
    r, ceil = table()
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.4), sharex=True)
    for ax, cell in zip(axes, CELLS):
        panel(ax, r, ceil, cell)
    axes[1].set_xticks(range(len(COLS)))
    axes[1].set_xticklabels([COL_NAME[a] for a in COLS])
    axes[1].get_xticklabels()[-1].set_fontweight("bold")
    axes[1].tick_params(axis="x", length=0, pad=4)
    fig.text(0.012, 0.47, "Own-track Pearson r", rotation=90, va="center", ha="left", fontsize=13)
    handles = [Line2D([], [], ls="", marker=style.MODEL_MARK[m], ms=7.5, color=style.MODEL_COL[m],
                      label=style.MODEL_NAME[m]) for m in MODELS]
    handles.append(Line2D([], [], color="0.6", lw=3, label="replicate ceiling"))
    fig.legend(handles=handles, loc="upper center", ncol=4, bbox_to_anchor=(0.53, 1.0), handletextpad=0.3,
               columnspacing=1.3, handlelength=1.4)
    fig.tight_layout(rect=(0.02, 0, 1, 0.88), h_pad=0.6)
    os.makedirs(OUT, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"bulk_assays.{ext}"), dpi=300)
    print("wrote", os.path.join(OUT, "bulk_assays.png"))


if __name__ == "__main__":
    main()
