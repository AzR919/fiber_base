"""Dec 11 slides: the CpG-flip test as a figure (replaces the slide's text).

Left: the edit, drawn by hand. An accessible read at a bound CTCF site; every CpG within 100 bp of the motif is set to
methylated (or to unmethylated) in the input, and the model is run again on the edited read. Control: the same edit
on CpGs 1.5 kb away from the motif.
Right: SMIF-mix's response on the sealed test (chr19, bound sites, accessible reads): per site, the median change of
predicted CTCF, ATAC and H3K4me3 over the site's edited reads; bar = median over sites, mean over seeds and the two
cell lines; dots = each seed in each cell line (blue HCT116, vermillion MCF-7).

Data: plots/sealed/cpg/cpg_C.tsv (plots_code/sealed/sealed_molecules.py, step cpg).

    python plots_code/26_dec_11/cpg_flip.py  ->  plots/26_dec_11/cpg_flip.{png,pdf}
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "paper_figs"))
import style as S  # noqa: E402

S.apply()
import matplotlib  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

DATA = "plots/sealed/cpg/cpg_C.tsv"
OUT = "plots/26_dec_11"
MODEL = "R1a-S"                                # SMIF-mix
ASSAYS = ["ctcf", "atac", "h3k4me3"]
MODES = [("meth", "methylate", S.FEATURE["CpG"], None),
         ("unmeth", "demethylate", "#9a9a9a", None),
         ("meth_distal", "methylate 1.5 kb away", "white", S.FEATURE["CpG"]),
         ("unmeth_distal", "demethylate 1.5 kb away", "white", "#9a9a9a")]
CELL_COL = {"HCT116_200U": S.CELL["HCT116_200U"], "MCF-7_200U": S.CELL["MCF_7_200U"]}
UNMETH = "#c8c8c8"

matplotlib.rcParams.update({"font.size": 12, "axes.labelsize": 12, "xtick.labelsize": 12, "ytick.labelsize": 11,
                            "legend.fontsize": 11, "axes.linewidth": 1.0})


def read(ax, y, cpg_col, label, motif_x=50, n_cpg=6):
    """One accessible read across a CTCF motif with its CpGs near the motif in the given colours."""
    ax.plot([4, 96], [y, y], color="0.25", lw=1.3, solid_capstyle="butt", zorder=1)
    ax.add_patch(Rectangle((28, y - 0.9), 44, 1.8, color=S.FEATURE["MSP"], lw=0, zorder=2))
    # outlined, not filled: the CpG ticks just below it are solid dark (5mC)
    ax.add_patch(Rectangle((motif_x - 3, y - 1.3), 6, 2.6, fc="white", ec="0.1", lw=1.2, zorder=3))
    xs = [34, 39, 44, 57, 62, 67][:n_cpg]
    for x, c in zip(xs, cpg_col):
        ax.plot([x, x], [y - 3.2, y - 1.5], color=c, lw=2.4, solid_capstyle="butt", zorder=4)
    ax.text(4, y + 2.2, label, fontsize=11.5, ha="left", va="bottom")


def schematic(ax):
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 40)
    ax.axis("off")
    before = [S.FEATURE["CpG"], UNMETH, UNMETH, S.FEATURE["CpG"], UNMETH, UNMETH]
    read(ax, 31, before, "an accessible read at a bound CTCF site")
    ax.text(50, 36.6, "CTCF motif", ha="center", va="bottom", fontsize=10.5, color="0.1")
    ax.annotate("", xy=(50, 18.5), xytext=(50, 24.5),
                arrowprops=dict(arrowstyle="-|>", color="0.25", lw=1.4, mutation_scale=16))
    ax.text(53, 21.5, "set every CpG within 100 bp\nto methylated (or unmethylated)", ha="left", va="center",
            fontsize=10.5)
    read(ax, 11, [S.FEATURE["CpG"]] * 6, "the same read, edited: run the model again")
    ax.text(4, 2.5, "control: the same edit on CpGs 1.5 kb away", fontsize=10.5, color="0.35", ha="left",
            va="center")
    hs = [Line2D([], [], ls="", marker="|", ms=11, mew=2.4, color=S.FEATURE["CpG"], label="methylated CpG"),
          Line2D([], [], ls="", marker="|", ms=11, mew=2.4, color=UNMETH, label="unmethylated CpG")]
    ax.legend(handles=hs, loc="upper right", bbox_to_anchor=(1.0, 1.08), frameon=False, fontsize=10,
              handletextpad=0.2, ncol=1)


def bars(ax):
    t = pd.read_csv(DATA, sep="\t")
    t = t[(t.model == MODEL) & (t.sites == "bound")]
    w = 0.2
    for j, (mode, name, fc, ec) in enumerate(MODES):
        for i, a in enumerate(ASSAYS):
            d = t[(t["mode"] == mode) & (t.assay == a)]
            x = i + (j - 1.5) * w
            ax.bar(x, d["median"].mean(), width=w * 0.9, color=fc, edgecolor=ec or fc, lw=1.4, zorder=2)
            for c, (cell, dc) in enumerate(d.groupby("sample", sort=True)):      # HCT116 left, MCF-7 right
                for k, (_, r) in enumerate(dc.sort_values("seed").iterrows()):
                    ax.scatter(x + (c - 0.5) * 0.09 + (k - 1) * 0.018, r["median"], s=11, color=CELL_COL[cell],
                               zorder=3, linewidth=0)
    ax.axhline(0, color="0.2", lw=1.0, zorder=1)
    ax.set_xticks(range(len(ASSAYS)))
    ax.set_xticklabels(["predicted " + S.ASSAY_NAME[a] for a in ASSAYS])
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("change after the edit\n(SMIF-mix, asinh units)")
    ax.yaxis.grid(True, color="#eeeeee", lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    hs = [Patch(fc=fc, ec=ec or fc, lw=1.4, label=name) for _, name, fc, ec in MODES]
    hs += [Line2D([], [], ls="", marker="o", ms=4.5, color=CELL_COL["HCT116_200U"], label="HCT116 seeds"),
           Line2D([], [], ls="", marker="o", ms=4.5, color=CELL_COL["MCF-7_200U"], label="MCF-7 seeds")]
    ax.legend(handles=hs, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3, frameon=False, fontsize=10.5,
              handlelength=1.2, handletextpad=0.4, columnspacing=1.0)


def main():
    fig = plt.figure(figsize=(12, 4.2))
    schematic(fig.add_axes([0.0, 0.06, 0.40, 0.86]))
    bars(fig.add_axes([0.50, 0.12, 0.49, 0.62]))
    os.makedirs(OUT, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"cpg_flip.{ext}"), dpi=300)
    print("wrote", os.path.join(OUT, "cpg_flip.png"))


if __name__ == "__main__":
    main()
