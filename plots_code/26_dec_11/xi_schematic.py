"""Dec 11 slides: schematic of the X-inactivation test (how reads and genes are split), for the slide before its results.

1. A female cell's reads in one phased block on chrX are split by haplotype (copy 1 / copy 2).
2. The inactive copy is called from the other silenced CGI promoters in the block: the copy whose reads are methylated
   there is the inactive X (Xi). The tested gene's own CpGs are left out of the call.
3. At the tested gene, the model's predictions on the active copy's reads minus those on the inactive copy's reads;
   one difference per gene, and the test asks whether the median over genes has the expected sign.

Drawn by hand (no data). Method: reports/Dec_04.md §3, plots_code/sealed/sealed_molecules.py (step xi).

    python plots_code/26_dec_11/xi_schematic.py  ->  plots/26_dec_11/xi_schematic.{png,pdf}
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "paper_figs"))
import style as S  # noqa: E402

S.apply()
import matplotlib  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle  # noqa: E402

OUT = "plots/26_dec_11"
matplotlib.rcParams.update({"font.size": 12})

XA, XI = S.XCOPY["Xa"], S.XCOPY["Xi"]
UNMETH = "#c8c8c8"
PROMS = [19, 31, 43]          # other silenced promoters in the block
GENE = 58                     # the tested gene
READS = {"copy 1": [21.5, 19.5, 17.5], "copy 2": [11.5, 9.5, 7.5]}
SPANS = [(11, 66), (14, 68), (10, 63)]


def step(ax, x, y, n, text):
    ax.add_patch(Circle((x, y), 1.25, color="#333333", zorder=5))
    ax.text(x, y - 0.05, str(n), color="white", ha="center", va="center", fontsize=11, fontweight="bold", zorder=6)
    ax.text(x + 2.1, y, text, ha="left", va="center", fontsize=12)


def cpg_ticks(ax, x, y, color, n=4, w=2.4):
    for k in range(n):
        xx = x - w / 2 + k * w / (n - 1)
        ax.plot([xx, xx], [y - 0.75, y + 0.75], color=color, lw=2.2, solid_capstyle="butt", zorder=4)


def main():
    fig = plt.figure(figsize=(12, 3.3))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 120)
    ax.set_ylim(0, 33)
    ax.axis("off")

    # the block on chrX with its promoters
    y0 = 26.5
    ax.plot([9, 69], [y0, y0], color="0.3", lw=2, solid_capstyle="butt")
    ax.text(9, y0 + 1.6, "one phased block on chrX", fontsize=11, color="0.35", va="bottom")
    for p in PROMS:
        ax.add_patch(Rectangle((p - 1.8, y0 - 0.9), 3.6, 1.8, color=XI, lw=0, zorder=3))
    ax.text(31, y0 - 2.0, "other silenced promoters", ha="center", va="top", fontsize=10.5, color=XI)
    ax.add_patch(Rectangle((GENE - 1.8, y0 - 0.9), 3.6, 1.8, fc="white", ec="0.1", lw=1.6, zorder=3))
    ax.text(GENE, y0 + 1.6, "tested gene", ha="center", va="bottom", fontsize=11, fontweight="bold")

    # reads of the two copies; CpGs: copy 2 methylated at the other promoters
    for (name, ys), meth in zip(READS.items(), [False, True]):
        for y, (a, b) in zip(ys, SPANS):
            ax.plot([a, b], [y, y], color="0.25", lw=1.3, solid_capstyle="butt", zorder=2)
            for p in PROMS:
                cpg_ticks(ax, p, y, XI if meth else UNMETH)
            cpg_ticks(ax, GENE, y, "#ececec")
    ax.text(8.5, 19.5, "copy 1", ha="right", va="center", fontsize=12, color=XA, fontweight="bold")
    ax.text(8.5, 9.5, "copy 2", ha="right", va="center", fontsize=12, color=XI, fontweight="bold")
    # the tested gene's own CpGs are not used for the call
    ax.add_patch(FancyBboxPatch((GENE - 2.6, 6.3), 5.2, 16.4, boxstyle="round,pad=0,rounding_size=0.8",
                                fc="none", ec="0.45", lw=1.1, ls=(0, (3, 2)), zorder=5))
    ax.text(GENE + 3.4, 14.5, "its own CpGs\nleft out", ha="left", va="center", fontsize=9.5, color="0.4")

    # steps 1 and 2
    step(ax, 3.5, 3.2, 1, "Split the reads by haplotype")
    step(ax, 36, 3.2, 2, "Methylated copy = inactive X")

    # step 3: compare the copies at the tested gene
    bx = fig.add_axes([0.69, 0.30, 0.10, 0.52])
    bx.bar([0, 1], [0.78, 0.18], color=[XA, XI], width=0.62)
    bx.set_xticks([0, 1])
    bx.set_xticklabels(["active\ncopy", "inactive\ncopy"], fontsize=10.5)
    bx.set_yticks([])
    bx.set_ylim(0, 1)
    bx.set_xlim(-0.6, 1.6)
    for s in ("top", "right", "left"):
        bx.spines[s].set_visible(False)
    bx.set_ylabel("predicted H3K4me3\non the gene's reads", fontsize=10.5)
    bx.annotate("", xy=(1.42, 0.18), xytext=(1.42, 0.78),
                arrowprops=dict(arrowstyle="<->", color="0.2", lw=1.3, shrinkA=0, shrinkB=0))
    ax.plot([GENE + 15, 75.5], [14.5, 14.5], color="0.5", lw=1.2)
    ax.annotate("", xy=(77.5, 14.5), xytext=(75.5, 14.5), arrowprops=dict(arrowstyle="-|>", color="0.5", lw=1.2))
    ax.text(97, 22, "one difference per gene:\nactive − inactive copy", ha="left", va="center", fontsize=11.5)
    ax.text(97, 12.5, "expected > 0 for active marks\n(ATAC, H3K4me3, H3K27ac),\n< 0 for H3K27me3", ha="left",
            va="center", fontsize=10.5, color="0.3")
    step(ax, 79, 3.2, 3, "Compare the copies at the tested gene")

    os.makedirs(OUT, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"xi_schematic.{ext}"), dpi=300)
    print("wrote", os.path.join(OUT, "xi_schematic.png"))


if __name__ == "__main__":
    main()
