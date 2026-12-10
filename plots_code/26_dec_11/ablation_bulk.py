"""Dec 11 slides: bulk effect of the input ablations (Nov 13), one panel for a slide.

Pearson r of each ablated model minus that of the all-inputs model (DEV4 at the time), per assay and as the mean
over assays, in the development cell types on chr21. Bars: mean of the two seeds (919 and 2); dots: each seed,
paired with the all-inputs model of the same seed.

Data: plots/26_nov_13/seeds/seeds_effects.tsv (plots_code/26_nov_13/seeds.py).

    python plots_code/26_dec_11/ablation_bulk.py  ->  plots/26_dec_11/ablation_bulk.{png,pdf}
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

DATA = "plots/26_nov_13/seeds/seeds_effects.tsv"
OUT = "plots/26_dec_11"
GROUP = "dev"

# ablation -> label, colour. Colours follow what was removed: CpG pink and accessibility green as in the paper's
# fiber glyphs; the two models that keep both inputs in greys (no FIRE, the one kept, darkest).
ABL = [("noFIRE", "No FIRE", "#111111"),
       ("m6aCpG", "m6A + CpG only", "#9a9a9a"),
       ("noAcc", "No accessibility (CpG only)", style.FEATURE["MSP"]),
       ("noCpG", "No CpG methylation", style.FEATURE["CpG"])]
ORDER = ["all"] + ["atac", "h3k4me1", "h3k27ac", "ctcf", "h3k9me3", "h3k4me3", "h3k27me3", "h3k36me3"]
NAME = dict(style.ASSAY_NAME, all="Mean")

# slide sizes: the figure is shown about 9 in wide, so text is set at slide sizes
matplotlib.rcParams.update({"font.size": 13, "axes.labelsize": 13, "xtick.labelsize": 11, "ytick.labelsize": 11,
                            "legend.fontsize": 12, "axes.linewidth": 1.0, "xtick.major.width": 1.0,
                            "ytick.major.width": 1.0, "xtick.major.size": 4, "ytick.major.size": 4})


def main():
    t = pd.read_csv(DATA, sep="\t")
    t = t[(t.metric == "r") & (t.group == GROUP)].set_index(["assay", "model"])

    fig, ax = plt.subplots(figsize=(10, 4.4))
    n = len(ABL)
    w = 0.19
    xs = np.arange(len(ORDER), dtype=float)
    xs[1:] += 0.5                                     # gap between the mean and the assays
    for j, (m, label, col) in enumerate(ABL):
        off = (j - (n - 1) / 2) * w
        for i, a in enumerate(ORDER):
            row = t.loc[(a, m)]
            x = xs[i] + off
            ax.bar(x, row.delta_mean, width=w * 0.92, color=col, label=label if i == 0 else None, zorder=2)
            ax.scatter([x, x], [row.delta_919, row.delta_2], s=11, color="white", edgecolor=col, linewidth=0.9,
                       zorder=3)
    ax.axhline(0, color="#333333", lw=1.0, zorder=1)
    ax.axvline((xs[0] + xs[1]) / 2, color="#cccccc", lw=1.0, ls=(0, (3, 3)), zorder=0)
    ax.set_xticks(xs)
    ax.set_xticklabels([NAME[a] for a in ORDER])
    ax.get_xticklabels()[0].set_fontweight("bold")
    ax.set_ylabel("Change in Pearson r\nvs. all inputs")
    ax.set_ylim(-0.27, 0.06)
    ax.set_yticks([-0.25, -0.2, -0.15, -0.1, -0.05, 0, 0.05])
    ax.yaxis.grid(True, color="#ececec", lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.set_xlim(xs[0] - 0.55, xs[-1] + 0.55)
    leg = ax.legend(loc="lower left", ncol=2, handlelength=1.2, columnspacing=1.4, borderaxespad=0.2)
    ax.text(xs[-1] + 0.5, 0.055, "bars: mean of 2 seeds; dots: each seed", ha="right", va="top", fontsize=10,
            color="#666666")
    fig.tight_layout()
    os.makedirs(OUT, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"ablation_bulk.{ext}"), dpi=300)
    print("wrote", os.path.join(OUT, "ablation_bulk.png"))


if __name__ == "__main__":
    main()
