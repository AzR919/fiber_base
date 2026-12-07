"""Paper Figure 3: the per-molecule tests. SMIF-mix's predictions differ between reads at the same locus the way
biology says (a-d), and the models compared differ in which tests they pass (e). Sealed test; per-read predictions
are means over SMIF-mix's three seeds.

  a  one bound CTCF site in HCT116 (picked by rule, fig23_data.py): every read's predicted CTCF over the motif by its
     state there; dashed: the mean over all its reads, the one value H0 would give every read
  b  every bound site: footprinted minus open reads' mean predicted CTCF, both cell types
  c  silenced X promoters in three unseen female cell lines: predicted H3K4me3 per read on the active and inactive copy
  d  per gene (and cell line), active minus inactive copy
  e  every model: the median effect of four tests per cell type or line; filled = the test passes (expected sign,
     Wilcoxon p < 0.01, in every seed for CTCF and CpG flips); the shaded side of 0 is the expected one; 0 is H0

Data: reports/figures/paper_figs/data/fig3_*.tsv (fig23_data.py).

    python plots_code/paper_figs/fig3.py   ->  reports/figures/paper_figs/fig3_molecules.{pdf,png}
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

D = "reports/figures/paper_figs/data"
CELLS = ["HCT116_200U", "MCF_7_200U"]
XCELLS = ["HG008_3E4", "GM25455_LCL", "HEK293T_200U"]
STATES = ["footprint", "open", "nucleosome"]
rng = np.random.default_rng(0)


def ax_in(fig, x, y, w, h, **kw):
    W, H = fig.get_size_inches()
    return fig.add_axes([x / W, y / H, w / W, h / H], **kw)


def title(ax, s):
    ax.text(0.0, 1.04, s, transform=ax.transAxes, fontsize=style.FS, ha="left", va="bottom")


def h0_label(ax, x, y=0.97):
    """Name the line at 0: the value of a model that gives every read of a locus the same prediction."""
    ax.annotate("$H_0$", (x, y), xycoords=ax.get_xaxis_transform(), xytext=(-1.5, 0), textcoords="offset points",
                fontsize=style.FS_SMALL, ha="right", va="top", color="0.3")


def panel_a(ax, ex):
    f = ex[ex.cell == "HCT116_200U"]
    for i, st in enumerate(STATES):
        v = f[f.state == st].pred.values
        ax.scatter(i + rng.uniform(-0.2, 0.2, len(v)), v, s=3.5, color=style.STATE[st], lw=0, alpha=0.85,
                   zorder=2)
        if len(v):
            ax.plot([i - 0.3, i + 0.3], [v.mean()] * 2, color="k", lw=1.0, zorder=3)
    m = f.pred.mean()
    ax.axhline(m, color="0.35", ls=(0, (3, 2)), lw=0.6, zorder=1)
    ax.text(2.0, m + 0.12, "mean of all reads", fontsize=style.FS_SMALL, va="bottom", ha="center", color="0.3")
    ax.set_xticks(range(3), [f"{st}\n({(f.state == st).sum()})" for st in STATES], linespacing=0.95)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.55, 2.55)
    ax.set_ylim(0, None)
    ax.set_ylabel("Predicted CTCF per read")
    title(ax, "One bound CTCF site, HCT116")


def panel_b(ax, sites):
    bins = np.linspace(-1.2, 2.9, 34)
    ymax = 0
    for c in CELLS:
        d = sites[sites.cell == c].d.values
        h, _ = np.histogram(d, bins)
        ax.stairs(h, bins, color=style.CELL[c], lw=0.8, fill=False)
        ax.stairs(h, bins, color=style.CELL[c], alpha=0.12, fill=True, lw=0)
        ymax = max(ymax, h.max())
    for k, c in enumerate(CELLS):
        d = sites[sites.cell == c].d.values
        med = np.median(d)
        ax.plot([med, med], [0, ymax * 1.08], color=style.CELL[c], lw=0.7, ls=(0, (3, 1.5)))
        ax.text(0.99, 0.97 - 0.13 * k, f"{style.CELL_NAME[c]}: median {med:+.2f}, {len(d)} sites",
                transform=ax.transAxes, ha="right", va="top", fontsize=style.FS_SMALL, color=style.CELL[c])
    ax.axvline(0, color="0.3", lw=0.5)
    h0_label(ax, 0.0, y=0.62)
    ax.set_ylim(0, ymax * 1.45)
    ax.set_xlabel("Footprinted $-$ open reads, per site")
    ax.set_ylabel("Sites")
    title(ax, "Every bound site")


def panel_c(ax, xf):
    data = [xf[xf["copy"] == c].pred.values for c in ["Xa", "Xi"]]
    parts = ax.violinplot(data, positions=[0, 1], showextrema=False, widths=0.78, points=200)
    for b, c in zip(parts["bodies"], ["Xa", "Xi"]):
        b.set_facecolor(style.XCOPY[c]); b.set_edgecolor("none"); b.set_alpha(0.75)
    for i, v in enumerate(data):
        q1, q2, q3 = np.percentile(v, [25, 50, 75])
        ax.plot([i, i], [q1, q3], color="white", lw=1.6, solid_capstyle="butt")
        ax.scatter([i], [q2], s=5, color="k", zorder=3, lw=0)
    ax.set_xticks([0, 1], [f"active\n({len(data[0]):,})", f"inactive\n({len(data[1]):,})"], linespacing=0.95)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.55, 1.55)
    ax.set_ylim(0, None)
    ax.set_ylabel("Predicted H3K4me3 per read")
    title(ax, "Silenced X promoters")


def panel_d(ax, xf):
    g = xf.groupby(["cell", "target", "copy"]).pred.mean().unstack("copy")
    d = (g["Xa"] - g["Xi"]).rename("d").reset_index()
    for i, c in enumerate(XCELLS):
        v = d[d.cell == c].d.values
        y = len(XCELLS) - 1 - i
        ax.scatter(v, y + rng.uniform(-0.22, 0.22, len(v)), s=1.6, color=style.XCOPY["Xa"], lw=0, alpha=0.55)
        q1, q2, q3 = np.percentile(v, [25, 50, 75])
        ax.plot([q1, q3], [y + 0.33] * 2, color="k", lw=1.0, solid_capstyle="butt")
        ax.plot([q2], [y + 0.33], marker="|", ms=4, mew=1.0, color="k")
        ax.text(3.95, y, f"{q2:+.2f}", fontsize=style.FS_SMALL, va="center", ha="left")
    ax.axvline(0, color="0.3", lw=0.5)
    h0_label(ax, 0.0)
    ax.set_yticks(range(len(XCELLS)), [style.XCELL_NAME[c] for c in XCELLS[::-1]])
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.6, len(XCELLS) - 0.35)
    ax.set_xlim(-3.6, 3.9)
    ax.set_xlabel("Active $-$ inactive copy, per gene")
    ax.text(3.95, len(XCELLS) - 0.45, "median", fontsize=style.FS_SMALL, va="bottom", ha="left")
    title(ax, "Per gene")


TESTS = [("ctcf", CELLS, +1, "CTCF footprint", "Predicted CTCF,\nfootprinted $-$ open"),
         ("xi_h3k4me3", XCELLS, +1, "X inactivation: H3K4me3", "Predicted H3K4me3,\nactive $-$ inactive"),
         ("xi_h3k27me3", XCELLS, -1, "X inactivation: H3K27me3", "Predicted H3K27me3,\nactive $-$ inactive"),
         ("cpg_ctcf", CELLS, -1, "CpG flip", "Predicted CTCF,\nmethylated $-$ as read")]


def panel_e(fig, x0, y0, w_tot, h, mt):
    gap = 0.2
    w = (w_tot - gap * (len(TESTS) - 1)) / len(TESTS)
    n = len(style.MODELS)
    axes = []
    for k, (test, samples, sign, name, xlabel) in enumerate(TESTS):
        ax = ax_in(fig, x0 + k * (w + gap), y0, w, h)
        t = mt[mt.test == test]
        lo, hi = min(t.effect.min(), 0), max(t.effect.max(), 0)
        pad = 0.12 * (hi - lo)
        lo, hi = lo - pad, hi + pad
        if sign > 0:
            ax.axvspan(0, hi, color=style.EXPECT_FILL, lw=0, zorder=0)
        else:
            ax.axvspan(lo, 0, color=style.EXPECT_FILL, lw=0, zorder=0)
        ax.axvline(0, color="0.3", lw=0.5, zorder=1)
        for j, m in enumerate(style.MODELS):
            y = n - 1 - j
            ax.axhline(y, color="0.9", lw=0.4, zorder=0)
            for s_i, s in enumerate(samples):
                r = t[(t.model == m) & (t["sample"] == s)]
                if r.empty:
                    continue
                r = r.iloc[0]
                yy = y + (s_i - (len(samples) - 1) / 2) * 0.2
                ax.scatter([r.effect], [yy], s=8, marker=style.MODEL_MARK[m], lw=0.6, zorder=3,
                           color=style.MODEL_COL[m], facecolor=style.MODEL_COL[m] if r.passes else "white")
        ax.set_xlim(lo, hi)
        ax.set_ylim(-0.6, n - 0.4)
        ax.set_yticks(range(n))
        ax.set_yticklabels([style.MODEL_NAME[m] for m in style.MODELS[::-1]] if k == 0 else [])
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel(xlabel, linespacing=0.95)
        ax.text(0.5, 1.03, name, transform=ax.transAxes, fontsize=style.FS, ha="center", va="bottom")
        axes.append(ax)
    return axes


def main():
    ex = pd.read_csv(f"{D}/fig3_ctcf_example.tsv", sep="\t")
    sites = pd.read_csv(f"{D}/fig3_ctcf_sites.tsv", sep="\t")
    xf = pd.read_csv(f"{D}/fig3_xi_fibers.tsv.gz", sep="\t")
    mt = pd.read_csv(f"{D}/fig3_models.tsv", sep="\t")

    W, H = style.FULL_W, 3.8
    fig = plt.figure(figsize=(W, H))
    yt, ht = 2.32, 1.2                       # top row
    panel_a(ax_in(fig, 0.42, yt, 1.2, ht), ex)
    panel_b(ax_in(fig, 2.07, yt, 1.45, ht), sites)
    panel_c(ax_in(fig, 3.97, yt, 0.95, ht), xf)
    panel_d(ax_in(fig, 5.55, yt, 1.2, ht), xf)
    for x, s in [(0.02, "a"), (1.72, "b"), (3.6, "c"), (5.05, "d")]:
        style.panel_letter(fig, x / W, 1 - 0.06 / H, s)

    ye, he = 0.5, 1.12                       # bottom row
    panel_e(fig, 0.82, ye, W - 0.82 - 0.08, he, mt)
    style.panel_letter(fig, 0.02 / W, (ye + he + 0.36) / H, "e")
    handles = [Line2D([], [], ls="", marker="o", ms=3.4, mew=0.6, color="k", label="passes"),
               Line2D([], [], ls="", marker="o", ms=3.4, mew=0.6, color="k", mfc="white", label="fails"),
               plt.Rectangle((0, 0), 1, 1, color=style.EXPECT_FILL, label="expected sign")]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(1 - 0.06 / W, (ye + he + 0.36) / H), ncol=3,
               handletextpad=0.3, columnspacing=1.0, handlelength=1.0)
    fig.text(0.82 / W, (ye + he + 0.22) / H, "Every model: median effect per cell type (CTCF, CpG flip) or "
             "unseen cell line (X inactivation)", fontsize=style.FS, ha="left", va="bottom")
    style.save(fig, "fig3_molecules")
    print("wrote reports/figures/paper_figs/fig3_molecules.{pdf,png}")


if __name__ == "__main__":
    main()
