"""Dec 11 slides: CTCF footprint test of the input ablations (Nov 13), one figure for a slide.

At bound CTCF sites on chr21, predicted signal on reads whose motif is protected (a footprint) minus that on open
reads at the same site, median over sites. Solid bars: predicted CTCF; light bars: predicted ATAC, the control for
specificity (both read states are accessible, so ATAC should differ little). Bars are the mean of the two seeds (919
and 2), dots each seed. One panel per development cell line (GM12878, K562).

Data: plots/26_nov_13/seeds/seeds_molecules.tsv (plots_code/26_nov_13/seeds.py).

    python plots_code/26_dec_11/ablation_ctcf.py  ->  plots/26_dec_11/ablation_ctcf.{png,pdf}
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
from matplotlib.colors import to_rgb  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

DATA = "plots/26_nov_13/seeds/seeds_molecules.tsv"
OUT = "plots/26_dec_11"
CELLS = [("GM12878", "GM12878"), ("K562_200U", "K562")]

# same colours as ablation_bulk.py; the all-inputs model in blue
MODELS = [("DEV4", "All inputs", "#0072B2"),
          ("noFIRE", "No FIRE", "#111111"),
          ("m6aCpG", "m6A + CpG\nonly", "#9a9a9a"),
          ("noCpG", "No CpG", style.FEATURE["CpG"]),
          ("noAcc", "CpG only\n(no m6A)", style.FEATURE["MSP"])]

matplotlib.rcParams.update({"font.size": 13, "axes.labelsize": 13, "axes.titlesize": 14, "xtick.labelsize": 11.5,
                            "ytick.labelsize": 11, "legend.fontsize": 12, "axes.linewidth": 1.0,
                            "xtick.major.width": 1.0, "ytick.major.width": 1.0, "xtick.major.size": 4,
                            "ytick.major.size": 4})


def light(col, f=0.6):
    r, g, b = to_rgb(col)
    return (r + (1 - r) * f, g + (1 - g) * f, b + (1 - b) * f)


def main():
    t = pd.read_csv(DATA, sep="\t")
    t = t[t.test == "ctcf_footprint"]
    val = t.set_index(["model", "sample", "readout", "seed"])["value"]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    w = 0.36
    xs = np.arange(len(MODELS))
    for ax, (cell, cname) in zip(axes, CELLS):
        for i, (m, _, col) in enumerate(MODELS):
            for k, (readout, c) in enumerate([("fp-open ctcf", col), ("fp-open atac", "white")]):
                s = [val[(m, cell, readout, sd)] for sd in (919, 2)]
                x = xs[i] + (k - 0.5) * w
                ax.bar(x, np.mean(s), width=w * 0.9, color=c, zorder=2,
                       edgecolor=col if k else "none", linewidth=1.4)
                ax.scatter([x, x], s, s=16, color="white", edgecolor=col, linewidth=1.0, zorder=3)
        ax.axhline(0, color="#333333", lw=1.0, zorder=1)
        ax.set_xticks(xs)
        ax.set_xticklabels([lab for _, lab, _ in MODELS])
        ax.set_title(cname)
        ax.yaxis.grid(True, color="#ececec", lw=0.8, zorder=0)
        ax.set_axisbelow(True)
        ax.set_xlim(-0.6, len(MODELS) - 0.4)
    axes[0].set_ylabel("Footprinted minus open reads\n(predicted, bound CTCF sites)")
    handles = [Patch(color="#555555", label="predicted CTCF"),
               Patch(facecolor="white", edgecolor="#555555", linewidth=1.4, label="predicted ATAC (control)")]
    axes[1].legend(handles=handles, loc="upper right", handlelength=1.2, borderaxespad=0.2)
    axes[1].text(len(MODELS) - 0.45, 1.0, "bars: mean of 2 seeds; dots: each seed", ha="right", va="top",
                 fontsize=10, color="#666666")
    axes[0].set_ylim(-0.05, 1.25)
    fig.tight_layout(w_pad=1.5)
    os.makedirs(OUT, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"ablation_ctcf.{ext}"), dpi=300)
    print("wrote", os.path.join(OUT, "ablation_ctcf.png"))


if __name__ == "__main__":
    main()
