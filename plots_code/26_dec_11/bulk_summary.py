"""Dec 11 slides: bulk accuracy of every model on the sealed test, one panel for a slide.

Own-track Pearson r of each model's averaged predictions with the ENCODE track of HCT116 and MCF-7 on chr19, as the
mean over the eight assays. Bars: mean over seeds; dots: each seed (Rules are fitted once, so one value). Dashed
lines: the replicate ceiling of each cell type (mean over assays), the highest r the tracks' noise allows.

Data: plots/sealed/evals/evals_table.tsv (the paper's Table 2 numbers; Nov_29_sealed.md).

    python plots_code/26_dec_11/bulk_summary.py  ->  plots/26_dec_11/bulk_summary.{png,pdf}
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

DATA = "plots/sealed/evals/evals_table.tsv"
OUT = "plots/26_dec_11"
CELLS = ["HCT116_200U", "MCF_7_200U"]
MODELS = ["R1a-S", "Pair-S", "R1a+F-S", "DEV4NF", "MLP-S", "Rules-S"]      # top to bottom

matplotlib.rcParams.update({"font.size": 13, "axes.labelsize": 13, "xtick.labelsize": 12, "ytick.labelsize": 13,
                            "legend.fontsize": 12, "axes.linewidth": 1.0, "xtick.major.width": 1.0,
                            "ytick.major.width": 1.0, "xtick.major.size": 4, "ytick.major.size": 4})


def main():
    t = pd.read_csv(DATA, sep="\t")
    t = t[t.assay == "mean"]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    h = 0.36
    for k, cell in enumerate(CELLS):
        own = t[t.test == f"own_{cell}"]
        r = own[own.readout == "r"].set_index("model")
        fr = own[own.readout == "frac_ceiling"].set_index("model")
        ceil = float((r["mean"] / fr["mean"]).median())
        col = style.CELL[cell]
        for i, m in enumerate(MODELS):
            y = i + (k - 0.5) * h
            v = r.loc[m]
            ax.barh(y, v["mean"], height=h * 0.9, color=col, alpha=0.9 if m == "R1a-S" else 0.75, zorder=2,
                    label=style.CELL_NAME[cell] if i == 0 else None)
            seeds = [float(s) for s in str(v["seeds"]).split()]
            if len(seeds) > 1:
                ax.scatter(seeds, [y] * len(seeds), s=14, color="white", edgecolor="#333333", linewidth=0.8,
                           zorder=3)
            ax.text(max([v["mean"]] + seeds) + 0.012, y, f"{v['mean']:.2f}", va="center", ha="left", fontsize=11, color="#333333")
        ax.plot([ceil, ceil], [-0.6, len(MODELS) - 0.4], color=col, lw=1.4, ls=(0, (4, 3)), zorder=1)
        ax.text(ceil, -0.62 - 0.28 * (1 - k), f"{style.CELL_NAME[cell]} ceiling {ceil:.2f}", ha="center",
                va="bottom", fontsize=10.5, color=col)
    ax.set_yticks(range(len(MODELS)))
    ax.set_yticklabels([style.MODEL_NAME[m] for m in MODELS])
    ax.get_yticklabels()[0].set_fontweight("bold")
    ax.invert_yaxis()
    ax.set_xlim(0, 0.95)
    ax.set_ylim(len(MODELS) - 0.45, -1.25)
    ax.set_xticks(np.arange(0, 0.95, 0.1))
    ax.set_xlabel("Own-track Pearson r on chr19 (mean over the 8 assays)")
    ax.xaxis.grid(True, color="#ececec", lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    from matplotlib.lines import Line2D
    hs, ls = ax.get_legend_handles_labels()
    hs.append(Line2D([], [], ls="", marker="o", ms=5, mfc="white", mec="#333333", mew=0.8))
    ls.append("each seed (bars: mean)")
    ax.legend(hs, ls, loc="upper left", ncol=3, handlelength=1.2, borderaxespad=0.1, columnspacing=1.5)
    fig.tight_layout()
    os.makedirs(OUT, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"bulk_summary.{ext}"), dpi=300)
    print("wrote", os.path.join(OUT, "bulk_summary.png"))


if __name__ == "__main__":
    main()
