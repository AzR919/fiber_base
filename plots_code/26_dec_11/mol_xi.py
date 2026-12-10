"""Dec 11 slides: the X-inactivation test, SMIF-mix, one slide figure.

Three female cell lines that no model has seen (HG008, GM25455, HEK293T); reads at silenced X promoters, split by
haplotype into the active and the inactive copy. Left: predicted H3K4me3 per read on each copy (white bar:
interquartile range; dot: median). Right: per gene and cell line, the active copy's mean minus the inactive copy's;
H0 gives 0. Per-read predictions are means over SMIF-mix's three seeds.

Data: reports/figures/paper_figs/data/fig3_xi_fibers.tsv.gz (paper_figs/fig23_data.py).

    python plots_code/26_dec_11/mol_xi.py  ->  plots/26_dec_11/mol_xi.{png,pdf}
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

D = "reports/figures/paper_figs/data"
OUT = "plots/26_dec_11"
XCELLS = ["HG008_3E4", "GM25455_LCL", "HEK293T_200U"]
rng = np.random.default_rng(0)

matplotlib.rcParams.update({"font.size": 13, "axes.labelsize": 13, "xtick.labelsize": 12, "ytick.labelsize": 12,
                            "legend.fontsize": 12, "axes.linewidth": 1.0, "xtick.major.width": 1.0,
                            "ytick.major.width": 1.0, "xtick.major.size": 4, "ytick.major.size": 4})


def left(ax, xf):
    data = [xf[xf["copy"] == c].pred.values for c in ["Xa", "Xi"]]
    parts = ax.violinplot(data, positions=[0, 1], showextrema=False, widths=0.8, points=200)
    for b, c in zip(parts["bodies"], ["Xa", "Xi"]):
        b.set_facecolor(style.XCOPY[c])
        b.set_edgecolor("none")
        b.set_alpha(0.8)
    for i, v in enumerate(data):
        q1, q2, q3 = np.percentile(v, [25, 50, 75])
        ax.plot([i, i], [q1, q3], color="white", lw=4, solid_capstyle="butt")
        ax.scatter([i], [q2], s=30, color="k", zorder=3, lw=0)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([f"active copy\n({len(data[0]):,} reads)", f"inactive copy\n({len(data[1]):,} reads)"])
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.55, 1.55)
    ax.set_ylim(0, None)
    ax.set_ylabel("Predicted H3K4me3 per read")
    ax.set_title("Reads at silenced X promoters", fontsize=13, loc="left")


def right(ax, xf):
    g = xf.groupby(["cell", "target", "copy"]).pred.mean().unstack("copy")
    d = (g["Xa"] - g["Xi"]).rename("d").reset_index()
    for i, c in enumerate(XCELLS):
        v = d[d.cell == c].d.dropna().values
        y = len(XCELLS) - 1 - i
        ax.scatter(v, y + rng.uniform(-0.25, 0.25, len(v)), s=9, color=style.XCOPY["Xa"], lw=0, alpha=0.5)
        q1, q2, q3 = np.percentile(v, [25, 50, 75])
        ax.plot([q1, q3], [y + 0.38] * 2, color="k", lw=2.0, solid_capstyle="butt")
        ax.plot([q2], [y + 0.38], marker="|", ms=10, mew=2.0, color="k")
        ax.text(3.95, y, f"{q2:+.2f}\n({len(v)} genes)", fontsize=11, va="center", ha="left")
        print(c, "genes", len(v), "median", round(q2, 3), "positive", round((v > 0).mean(), 3))
    ax.axvline(0, color="0.3", lw=1.0)
    ax.text(-0.08, len(XCELLS) - 0.45, "H0", ha="right", va="bottom", fontsize=11, color="0.3")
    ax.set_yticks(range(len(XCELLS)))
    ax.set_yticklabels([style.XCELL_NAME[c] for c in XCELLS[::-1]])
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.6, len(XCELLS) - 0.3)
    ax.set_xlim(-3.6, 3.9)
    ax.set_xlabel("Active − inactive copy, per gene")
    ax.text(3.95, len(XCELLS) - 0.45, "median", fontsize=11, va="bottom", ha="left")
    ax.set_title("Per gene, in each unseen cell line", fontsize=13, loc="left")


def main():
    xf = pd.read_csv(f"{D}/fig3_xi_fibers.tsv.gz", sep="\t")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), gridspec_kw={"width_ratios": [0.8, 1.2], "wspace": 0.35})
    left(axes[0], xf)
    right(axes[1], xf)
    fig.tight_layout(rect=(0, 0, 0.93, 1))
    os.makedirs(OUT, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"mol_xi.{ext}"), dpi=300)
    print("wrote", os.path.join(OUT, "mol_xi.png"))


if __name__ == "__main__":
    main()
