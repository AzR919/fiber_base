"""Dec 11 slides: one held-out locus in the mixture, both cell lines (slide-size version of the paper's Figure 1c, left).

Near CCNP, chr19:40,223,000-40,228,000 (held-out chromosome), H3K4me3, where HCT116 and MCF-7 are marked in different
places. SMIF-mix (R1a-S seed 919) was trained on the HCT116 + MCF-7 mixture only, never on either cell's own track,
and is never told which cell a read comes from.
  top     each cell's average over its own fibers (lines) against its own ENCODE track (filled) and the mixture's track
          (dashed), which is the only label SMIF-mix saw
  bottom  every fiber of both cells, grouped by cell (grouping for display only), ranked by predicted H3K4me3

Data: reports/figures/paper_figs/data/fig1_locus_mix.npz, fig1_bulk_mix.npz (plots_code/paper_figs/fig1_data.py).

    python plots_code/26_dec_11/mix_locus.py  ->  plots/26_dec_11/mix_locus.{png,pdf}
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "paper_figs"))
import fig1  # noqa: E402  (applies the paper style)
import style as S  # noqa: E402

import matplotlib  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

OUT = "plots/26_dec_11"
CELLS = fig1.CELLS
ASSAY = fig1.ASSAY
L = fig1.L

matplotlib.rcParams.update({"font.size": 13, "axes.labelsize": 13, "xtick.labelsize": 11, "ytick.labelsize": 11,
                            "legend.fontsize": 11.5, "axes.linewidth": 1.0, "xtick.major.width": 1.0,
                            "ytick.major.width": 1.0, "xtick.major.size": 4, "ytick.major.size": 4})


def load():
    """fig1.load without the pickled (object) arrays, which the local numpy can't read; H3K4me3 only."""
    D = fig1.DATA
    z = np.load(os.path.join(D, "fig1_locus_mix.npz"), allow_pickle=False)
    b = np.load(os.path.join(D, "fig1_bulk_mix.npz"), allow_pickle=False)
    d = {"bulk": {c: {ASSAY: np.arcsinh(b[f"{c}::{ASSAY}"].astype(float))} for c in CELLS}}
    for c in CELLS:
        d[c] = {"mask": z[f"{c}::mask"], "inputs": z[f"{c}::inputs"],
                "region": tuple(int(v) for v in z[f"{c}::region"]),
                "pred": {ASSAY: z[f"{c}::pred_{ASSAY}"].astype(float)}}
    return d


def main():
    d = load()
    xx = np.arange(L)
    FW, FH = 10, 5.6
    fig = plt.figure(figsize=(FW, FH))
    ax_at = lambda x, y, w, h: fig.add_axes([x / FW, y / FH, w / FW, h / FH])
    cx, cw = 1.35, 7.7
    fig.text(cx / FW, 5.3 / FH, "Held-out locus near CCNP, chr19:40,223,000–40,228,000: the two lines marked in different places",
             fontsize=13, ha="left", va="bottom")

    # top: per-cell average of the fibers against each cell's own track and the mixture's
    ax = ax_at(cx, 3.05, cw, 1.55)
    for c in CELLS:
        ax.fill_between(xx, 0, d["bulk"][c][ASSAY], color=S.CELL[c], alpha=0.2, lw=0)
    ax.plot(xx, fig1.mixture_track(d), color=S.MIX, lw=1.3, ls=(0, (3, 1.5)))
    for c in CELLS:
        ax.plot(xx, fig1.fiber_avg(d[c]), color=S.CELL[c], lw=2.2)
    ax.set_xlim(0, L)
    ax.set_ylim(0, 5.2)
    ax.set_yticks([0, 2, 4])
    ax.set_ylabel("H3K4me3\n(asinh FC)")
    ax.tick_params(labelbottom=False)
    handles = [Line2D([], [], color=S.CELL[CELLS[0]], lw=2.2, label="SMIF-mix, mean of HCT116 fibers"),
               Line2D([], [], color=S.CELL[CELLS[1]], lw=2.2, label="SMIF-mix, mean of MCF-7 fibers"),
               Patch(color="0.6", alpha=0.35, label="ENCODE, each cell's own track"),
               Line2D([], [], color=S.MIX, lw=1.3, ls=(0, (3, 1.5)), label="mixture track (the only label)")]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(cx / FW, 4.62 / FH), ncol=2, handlelength=1.8,
               columnspacing=1.5, borderaxespad=0, borderpad=0.1)

    # bottom: every fiber's prediction, grouped by cell
    ax2 = ax_at(cx, 0.55, cw, 2.38)
    rows, cell_of = [], []
    for c in CELLS:
        o, _ = fig1.order(d[c])
        for f in o:
            rows.append(np.where(d[c]["mask"][f], d[c]["pred"][ASSAY][f], np.nan))
            cell_of.append(c)
    heat = np.array(rows)
    import copy
    cmap = copy.copy(plt.get_cmap(S.HEAT_CMAP))
    cmap.set_bad("0.88")
    im = ax2.imshow(heat, aspect="auto", cmap=cmap, vmin=0, vmax=np.nanpercentile(heat, 99), interpolation="nearest",
                    extent=(0, L, len(rows), 0))
    ax2.axhline(cell_of.count(CELLS[0]), color="white", lw=2.0)
    ax2.set_xlim(0, L)
    ax2.set_yticks([])
    ax2.spines["left"].set_visible(False)
    ax2.set_xlabel("Position in window (bp)")
    strip = ax_at(cx - 0.12, 0.55, 0.08, 2.38)
    strip.imshow(np.array([[CELLS.index(c)] for c in cell_of]), aspect="auto", vmin=0, vmax=1,
                 cmap=matplotlib.colors.ListedColormap([S.CELL[c] for c in CELLS]), extent=(0, 1, len(rows), 0),
                 interpolation="nearest")
    strip.axis("off")
    start = 0
    for c in CELLS:
        n = cell_of.count(c)
        mid = start + n / 2
        fig.text((cx - 0.2) / FW, (0.55 + 2.38 * (1 - mid / len(rows))) / FH, f"{S.CELL_NAME[c]}\n{n} fibers",
                 ha="right", va="center", fontsize=12, color=S.CELL[c])
        start += n
    cax = ax_at(cx + cw + 0.1, 0.55, 0.12, 2.38)
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("predicted H3K4me3 per fiber", fontsize=11)
    cb.ax.tick_params(labelsize=10)

    os.makedirs(OUT, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"mix_locus.{ext}"), dpi=300)
    print("wrote", os.path.join(OUT, "mix_locus.png"), {S.CELL_NAME[c]: cell_of.count(c) for c in CELLS})


if __name__ == "__main__":
    main()
