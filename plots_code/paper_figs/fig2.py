"""Paper Figure 2: bulk accuracy per assay. Own-track Pearson r of every model on chr19, per cell type and assay, with
the replicate ceiling of each track (the highest r its noise allows). Means over seeds, bars one standard deviation.

Data: reports/figures/paper_figs/data/fig2_bulk.tsv (fig23_data.py). The ceiling is r / (fraction of ceiling), the
same for every model of one cell type and assay.

    python plots_code/paper_figs/fig2.py   ->  reports/figures/paper_figs/fig2_bulk.{pdf,png}
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import style  # noqa: E402

style.apply()
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

DATA = "reports/figures/paper_figs/data/fig2_bulk.tsv"
CELLS = ["HCT116_200U", "MCF_7_200U"]


def table():
    t = pd.read_csv(DATA, sep="\t")
    t["cell"] = t.test.str.replace("own_", "", regex=False)
    own = t[t.test.str.startswith("own_")]
    r = own[own.readout == "r"].set_index(["model", "cell", "assay"])
    fr = own[own.readout == "frac_ceiling"].set_index(["model", "cell", "assay"])
    ceil = (r["mean"] / fr["mean"]).groupby(["cell", "assay"]).median()
    return r, ceil


def panel(ax, r, ceil, cell):
    n = len(style.MODELS)
    off = (np.arange(n) - (n - 1) / 2) * 0.105
    for i, a in enumerate(style.ASSAYS):
        c = ceil.get((cell, a), np.nan)
        ax.plot([i - 0.38, i + 0.38], [c, c], color="0.55", lw=1.6, solid_capstyle="butt", zorder=1)
        for j, m in enumerate(style.MODELS):
            if (m, cell, a) not in r.index:
                continue
            v = r.loc[(m, cell, a)]
            x = i + off[j]
            sd = v["std"] if v["size"] > 1 else 0
            if sd > 0:
                ax.plot([x, x], [v["mean"] - sd, v["mean"] + sd], color=style.MODEL_COL[m], lw=0.5, zorder=2)
            ax.scatter([x], [v["mean"]], s=9, marker=style.MODEL_MARK[m], lw=0.6, zorder=3,
                       color=style.MODEL_COL[m],
                       facecolor="white" if m in style.MODEL_HOLLOW else style.MODEL_COL[m])
    ax.axhline(0, color="0.3", lw=0.4, zorder=0)
    ax.set_xticks(range(len(style.ASSAYS)), [style.ASSAY_NAME[a] for a in style.ASSAYS], rotation=35, ha="right",
                  rotation_mode="anchor")
    ax.tick_params(axis="x", length=0, pad=2)
    for i in range(1, len(style.ASSAYS)):
        ax.axvline(i - 0.5, color="0.92", lw=0.4, zorder=0)
    ax.set_xlim(-0.55, len(style.ASSAYS) - 0.45)
    ax.set_ylim(-0.08, 1.0)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.text(0.0, 1.0, style.CELL_NAME[cell], transform=ax.transAxes, color=style.CELL[cell], fontsize=style.FS_LABEL,
            fontweight="bold", ha="left", va="bottom")


def main():
    r, ceil = table()
    W, H = style.FULL_W, 2.05
    fig = plt.figure(figsize=(W, H))
    left, gap, right, bottom, top = 0.42, 0.42, 0.06, 0.46, 0.42
    w = (W - left - gap - right) / 2
    axes = []
    for k, cell in enumerate(CELLS):
        ax = fig.add_axes([(left + k * (w + gap)) / W, bottom / H, w / W, (H - bottom - top) / H])
        panel(ax, r, ceil, cell)
        axes.append(ax)
        style.panel_letter(fig, (left + k * (w + gap) - 0.36) / W, 1 - 0.18 / H, "ab"[k])
    axes[0].set_ylabel("Own-track Pearson $r$")
    axes[1].set_yticklabels([])

    handles = [Line2D([], [], ls="", marker=style.MODEL_MARK[m], ms=3.6, mew=0.6, color=style.MODEL_COL[m],
                      mfc="white" if m in style.MODEL_HOLLOW else style.MODEL_COL[m], label=style.MODEL_NAME[m])
               for m in style.MODELS]
    handles.append(Line2D([], [], color="0.55", lw=1.6, label="replicate ceiling"))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=len(handles),
               handletextpad=0.3, columnspacing=1.2, borderaxespad=0.3, handlelength=1.3)
    style.save(fig, "fig2_bulk")
    print("wrote reports/figures/paper_figs/fig2_bulk.{pdf,png}")
    print(ceil.unstack(0).round(3).to_string())


if __name__ == "__main__":
    main()
