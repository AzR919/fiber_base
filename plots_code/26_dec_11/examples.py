"""Dec 11 slides, example section: what the project outputs, per-read imputation at chr19 example loci.

Figures (each for the loci in SPECS; all chr19, held out; seed 919 of each model):
  ex_single_<locus>_<assay>   one cell line, SMIF-mix: its ENCODE track vs the mean over its reads; every read
                              (heatmap, ranked); three example reads (measured fiber + prediction)
  ex_mix_<locus>_<assay>      both cell lines, SMIF-mix: each line's read mean vs its own track and the mixture's;
                              every read of both lines
  ex_marks_<locus>            three reads, all 8 predicted marks per read (what one molecule gets)
  ex_models_<locus>_<assay>   the same reads, in the same order, under every model (heatmaps), and each model's
                              read mean vs ENCODE
  ex_models_reads_<locus>_<assay>  three reads, each model's prediction on that read, against ENCODE

Data: plots/26_dec_11/data/examples_<model>.npz, examples_bulk.npz (examples_data.py, on nibi).

    python plots_code/26_dec_11/examples.py  ->  plots/26_dec_11/examples/*.png
"""
import copy
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "paper_figs"))
import fig1  # noqa: E402  (applies the paper style; draw_fiber)
import style as S  # noqa: E402

import matplotlib  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

D = "plots/26_dec_11/data"
OUT = "plots/26_dec_11/examples"
CELLS = ["HCT116_200U", "MCF_7_200U"]
MODELS = ["R1a-S", "Pair-S", "DEV4NF", "MLP-S", "Rules-S"]
MCOL = dict(S.MODEL_COL)
REGION = (2000, 3000)          # the 1 kb target in the middle of each 5 kb window (reads are ranked on it)

# (locus, gene label, assay, cell for the single-cell figures or None, what the locus is)
SPECS = [
    ("bulk_active_HCT116_17235", "NR2F6 promoter", "h3k4me3", "HCT116_200U", "active in HCT116 only"),
    ("bulk_active_MCF7_37594", "ZNF540 promoter", "h3k4me3", "MCF_7_200U", "active in MCF-7 only"),
    ("fig1mix_h3k4me3_0_CCNP", "near CCNP", "h3k4me3", None, "both lines marked, in different places"),
    ("fig1mix_h3k4me3_7_PALM3", "PALM3", "h3k4me3", None, "both lines marked, in different places"),
    ("bulk_enhancer_38686", "ACTN4 enhancer", "h3k27ac", "HCT116_200U", "enhancer"),
    ("bulk_promoter_shared_15379", "AKAP8 promoter", "h3k4me3", "HCT116_200U", "active in both lines"),
]
# more single-cell-line figures, one per remaining assay (fig_single only); loci and cells from the 30 Nov selection
# (plots/26_nov_30/bulk/selection_bulk.tsv: the cell where the locus carries the mark)
EXTRA_SINGLE = [
    ("bulk_active_HCT116_17235", "NR2F6 promoter", "atac", "HCT116_200U", "active in HCT116 only"),
    ("bulk_active_HCT116_1748", "ENSG00000267073 promoter", "h3k27ac", "HCT116_200U", "active in HCT116 only"),
    ("bulk_enhancer_13170", "RPL12P42 enhancer", "h3k4me1", "HCT116_200U", "enhancer"),
    ("bulk_gene_body_7081", "ZNF557 gene body", "h3k36me3", "HCT116_200U", "transcribed gene body"),
    ("bulk_polycomb_13054", "NFIX", "h3k27me3", "MCF_7_200U", "Polycomb-repressed in MCF-7"),
    ("bulk_heterochromatin_52115", "ZNF616", "h3k9me3", "MCF_7_200U", "heterochromatin, a ZNF gene"),
]
FIRE_COL = "#E41A1C"           # FIRE patches: shown on the reads although no compared model uses them

matplotlib.rcParams.update({"font.size": 12, "axes.labelsize": 12, "xtick.labelsize": 10.5, "ytick.labelsize": 10.5,
                            "legend.fontsize": 11, "axes.linewidth": 1.0, "xtick.major.width": 1.0,
                            "ytick.major.width": 1.0, "xtick.major.size": 3.5, "ytick.major.size": 3.5})


# ------------------------------------------------------------------------------------------------ data
def load():
    m = {k: np.load(os.path.join(D, f"examples_{k}.npz"), allow_pickle=False) for k in MODELS}
    b = np.load(os.path.join(D, "examples_bulk.npz"), allow_pickle=False)
    assays = [str(a) for a in m["R1a-S"]["assays"]]
    return m, b, assays


def cell_data(m, assays, model, cell, locus, assay=None):
    z = m[model]
    mask = z[f"{cell}::{locus}::mask"]
    pred = z[f"{cell}::{locus}::pred"].astype(float)
    if assay is not None:
        pred = pred[:, assays.index(assay)]
    return mask, z[f"{cell}::{locus}::inputs"], pred


def bulk(b, cell, locus, assay):
    return np.arcsinh(b[f"{cell}::{locus}::{assay}"].astype(float))


def mixture(b, locus, assay):
    return np.arcsinh(0.5 * b[f"{CELLS[0]}::{locus}::{assay}"] + 0.5 * b[f"{CELLS[1]}::{locus}::{assay}"])


def read_mean(mask, pred):
    n = mask.sum(0)
    return np.where(n >= 3, (pred * mask).sum(0) / np.maximum(n, 1), np.nan)


def central(mask, pred):
    a, c = REGION
    mm = mask[:, a:c]
    return np.where(mm.sum(1) > 200, (pred[:, a:c] * mm).sum(1) / np.maximum(mm.sum(1), 1), np.nan)


def ranking(mask, pred):
    v = central(mask, pred)
    return np.argsort(-np.nan_to_num(v, nan=-9)), v


def picks(mask, pred):
    """Three reads covering the target well: highest, middle and lowest predicted value over it (by rule)."""
    o, v = ranking(mask, pred)
    good = [f for f in o if np.isfinite(v[f]) and mask[f].mean() > 0.6]
    if len(good) < 3:
        good = [f for f in o if np.isfinite(v[f])]
    return [good[0], good[len(good) // 2], good[-1]]


def heat(ax, mask, pred, order, vmax, cmap):
    rows = np.where(mask[order], pred[order], np.nan)
    return ax.imshow(rows, aspect="auto", cmap=cmap, vmin=0, vmax=vmax, interpolation="nearest",
                     extent=(0, rows.shape[1], len(rows), 0))


def cmap_():
    c = copy.copy(plt.get_cmap(S.HEAT_CMAP))
    c.set_bad("0.88")
    return c


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, f"{name}.png"), dpi=250)
    plt.close(fig)
    print("wrote", os.path.join(OUT, f"{name}.png"))


def title(fig, s, y=0.985):
    fig.text(0.012, y, s, fontsize=13, ha="left", va="top")


ANAME = S.ASSAY_NAME


def short(gene):
    """File-name label of a locus: the gene name."""
    return gene.split()[-1] if gene.startswith("near") else gene.split()[0]


# ------------------------------------------------------------------------------------------------ figures
# ------------------------------------------------------------------------------------------------ reads
def draw_read(ax, inp, mask, L, h=0.32):
    """A Fiber-seq read as measured: span (line), nucleosomes (grey), accessible patches (green), m6A as pink ticks
    above and methylated CpGs as dark ticks below, the same size, so both are easy to see."""
    from matplotlib.patches import FancyBboxPatch, Rectangle
    ax.set_xlim(0, L)
    ax.set_ylim(-1, 1)
    ax.axis("off")
    if not mask.any():
        return
    s, e = np.where(mask)[0][[0, -1]]
    ax.plot([s, e], [0, 0], color="0.25", lw=0.6, solid_capstyle="butt", zorder=1)
    for a, c in fig1.runs((inp[2] > 0) & mask):
        ax.add_patch(Rectangle((a, -h * 0.55), c - a, h * 1.1, color=S.FEATURE["MSP"], lw=0, zorder=2))
    if inp.shape[0] > 4:                         # FIRE patches (a subset of MSPs) on the same line, in their own colour
        for a, c in fig1.runs((inp[4] > 0) & mask):
            ax.add_patch(Rectangle((a, -h * 0.55), c - a, h * 1.1, color=FIRE_COL, lw=0, zorder=2.5))
    for a, c in fig1.runs((inp[3] > 0) & mask):
        ax.add_patch(FancyBboxPatch((a, -h), c - a, 2 * h, boxstyle="round,pad=0,rounding_size=20",
                                    fc=S.FEATURE["nuc"], ec="none", zorder=3, mutation_aspect=0.004))
    on = np.where((inp[0] > 0) & mask)[0]
    ax.vlines(on, h + 0.12, 0.98, color=S.FEATURE["m6A"], lw=0.35, zorder=4)
    cpg = np.where((inp[1] > 0) & mask)[0]
    ax.vlines(cpg, -0.98, -h - 0.12, color=S.FEATURE["CpG"], lw=1.1, zorder=4)


def _states(fig, x, y, ncol=5, fontsize=9.5):
    items = [("nucleosome", S.FEATURE["nuc"], "s"), ("accessible patch", S.FEATURE["MSP"], "s"),
             ("FIRE patch (not used)", FIRE_COL, "s"),
             ("m6A (above)", S.FEATURE["m6A"], "|"), ("methylated CpG (below)", S.FEATURE["CpG"], "|")]
    hs = [Line2D([], [], ls="", marker=mk, ms=8 if mk == "s" else 10, color=c, mew=1.6, label=n)
          for n, c, mk in items]
    fig.legend(handles=hs, loc="upper left", bbox_to_anchor=(x, y), ncol=ncol, fontsize=fontsize, handletextpad=0.2,
               columnspacing=0.9, borderaxespad=0)


def picks_n(mask, pred, n):
    """n reads spread evenly over the ranking (highest to lowest over the target), each covering most of the window."""
    o, v = ranking(mask, pred)
    good = [f for f in o if np.isfinite(v[f]) and mask[f].mean() > 0.6]
    if len(good) < n:
        good = [f for f in o if np.isfinite(v[f])]
    idx = np.unique(np.round(np.linspace(0, len(good) - 1, n)).astype(int))
    return [good[i] for i in idx], o


# ------------------------------------------------------------------------------------------------ figures
N_SINGLE = 7


def fig_single(m, b, assays, locus, gene, assay, cell, what):
    """One column: the line's ENCODE track vs the mean over its reads, every read (heatmap), then N_SINGLE reads
    spread over the ranking, each with its measured input and its prediction (as in the Oct 30 single-molecule
    figures)."""
    from matplotlib import gridspec
    mask, inp, pred = cell_data(m, assays, "R1a-S", cell, locus, assay)
    L = mask.shape[1]
    xx = np.arange(L)
    track = bulk(b, cell, locus, assay)
    col = S.CELL[cell]
    ex, o = picks_n(mask, pred, N_SINGLE)
    vmax = max(np.nanpercentile(np.where(mask, pred, np.nan), 99), 1)
    n = len(ex)
    fig = plt.figure(figsize=(9, 3.6 + 1.05 * n))
    heights = [1.25, 0.3, 2.0, 0.35] + [0.36, 0.62, 0.22] * n
    gs = gridspec.GridSpec(len(heights), 2, height_ratios=heights, width_ratios=[1, 0.018], hspace=0.0, wspace=0.07,
                           left=0.11, right=0.92, top=1 - 0.75 / fig.get_size_inches()[1], bottom=0.85 / fig.get_size_inches()[1])
    title(fig, f"{gene} (chr19, held out): {ANAME[assay]}, {S.CELL_NAME[cell]} reads, SMIF-mix ({what})",
          y=1 - 0.08 / fig.get_size_inches()[1])
    ax = fig.add_subplot(gs[0, 0])
    ax.fill_between(xx, 0, track, color="0.6", alpha=0.4, lw=0, label=f"ENCODE ({S.CELL_NAME[cell]})")
    ax.plot(xx, read_mean(mask, pred), color=col, lw=2.0, label="SMIF-mix: mean over the reads")
    ax.axvspan(*REGION, color="#f5d78e", alpha=0.3, lw=0)
    ax.set_xlim(0, L)
    ax.set_ylim(0, max(np.nanmax(track), np.nanmax(read_mean(mask, pred))) * 1.12 + 0.1)
    ax.set_ylabel("asinh FC")
    ax.tick_params(labelbottom=False)
    ax2 = fig.add_subplot(gs[2, 0])
    im = heat(ax2, mask, pred, o, vmax, cmap_())
    ax2.set_yticks([])
    ax2.set_ylabel(f"{len(o)} reads,\nranked", color=col)
    ax2.tick_params(labelbottom=False)
    for k, f in enumerate(ex):
        ax2.annotate(str(k + 1), (L, list(o).index(f) + 0.5), xytext=(4, 0), textcoords="offset points",
                     ha="left", va="center", fontsize=8.5, annotation_clip=False)
    cax = fig.add_subplot(gs[2, 1])
    fig.colorbar(im, cax=cax).ax.tick_params(labelsize=8.5)
    nrank = int(np.isfinite(central(mask, pred)).sum())
    for k, f in enumerate(ex):
        r0 = 4 + 3 * k
        axf = fig.add_subplot(gs[r0, 0])
        draw_read(axf, inp[f], mask[f], L)
        axf.set_title(f"read {k + 1}: rank {list(o).index(f) + 1} of {nrank} over the target", fontsize=9.5,
                      loc="left", pad=1)
        axp = fig.add_subplot(gs[r0 + 1, 0])
        p = np.where(mask[f], pred[f], np.nan)
        axp.axvspan(*REGION, color="#f5d78e", alpha=0.3, lw=0)
        axp.fill_between(xx, 0, np.nan_to_num(p), color=col, alpha=0.2, lw=0)
        axp.plot(xx, p, color=col, lw=1.3)
        axp.plot(xx, track, color="0.2", lw=0.8, ls=(0, (3, 1.5)))
        axp.set_xlim(0, L)
        axp.set_ylim(0, max(vmax, np.nanmax(track)) * 1.1)
        axp.tick_params(labelsize=8.5, labelbottom=(k == n - 1))
        if k == n - 1:
            axp.set_xlabel("Position in window (bp)")
    fig.legend(handles=[Patch(color="0.6", alpha=0.45, label=f"ENCODE ({S.CELL_NAME[cell]})"),
                        Line2D([], [], color=col, lw=2.0, label="SMIF-mix: mean over the reads"),
                        Line2D([], [], color=col, lw=1.3, label="SMIF-mix: this read"),
                        Line2D([], [], color="0.2", lw=0.8, ls=(0, (3, 1.5)), label="ENCODE on each read (= H0)"),
                        Patch(color="#f5d78e", alpha=0.5, label="1 kb target (reads ranked on it)")],
               loc="upper left", bbox_to_anchor=(0.11, 1 - 0.36 / fig.get_size_inches()[1]), ncol=3, fontsize=9,
               handlelength=1.5, columnspacing=1.0, borderaxespad=0)
    _states(fig, 0.11, 0.28 / fig.get_size_inches()[1], fontsize=9)
    save(fig, f"ex_single_{short(gene)}_{assay}")


MARK_ORDER = ["atac", "ctcf", "h3k4me3", "h3k27ac", "h3k4me1", "h3k36me3", "h3k27me3", "h3k9me3"]
# h3k4me1 is brown, not the Okabe-Ito pink: pink means m6A on the read glyphs drawn in the same figure
MARK_COL = {"atac": "#009E73", "ctcf": "#56B4E9", "h3k4me3": "#D55E00", "h3k27ac": "#E69F00", "h3k4me1": "#8c564b",
            "h3k36me3": "#0072B2", "h3k27me3": "#6a3d9a", "h3k9me3": "#555555"}


def fig_marks(m, b, assays, locus, gene, cell, what):
    """Three reads, the 8 marks SMIF-mix predicts on each, as line charts (one row per mark, the same y range for a
    mark across the three reads)."""
    from matplotlib import gridspec
    mask, inp, pred = cell_data(m, assays, "R1a-S", cell, locus)
    a0 = assays.index("h3k4me3")
    ex = picks(mask, pred[:, a0])
    L = mask.shape[1]
    xx = np.arange(L)
    fig = plt.figure(figsize=(10, 6.4))
    gs = gridspec.GridSpec(1 + len(MARK_ORDER), 3, height_ratios=[0.9] + [1] * len(MARK_ORDER), hspace=0.18,
                           wspace=0.06, left=0.135, right=0.99, top=0.86, bottom=0.08)
    title(fig, f"{gene} (chr19, held out), {S.CELL_NAME[cell]}: three reads, the 8 marks SMIF-mix predicts on each")
    names = ["read a: highest H3K4me3", "read b: middle", "read c: lowest"]
    for k, f in enumerate(ex):
        axf = fig.add_subplot(gs[0, k])
        draw_read(axf, inp[f], mask[f], L)
        axf.set_title(names[k], fontsize=11, pad=2)
        for i, a in enumerate(MARK_ORDER):
            j = assays.index(a)
            top = np.nanmax(np.where(mask[ex], pred[ex, j], np.nan)) * 1.1
            ax = fig.add_subplot(gs[1 + i, k])
            p = np.where(mask[f], pred[f, j], np.nan)
            ax.fill_between(xx, 0, np.nan_to_num(p), color=MARK_COL[a], alpha=0.25, lw=0)
            ax.plot(xx, p, color=MARK_COL[a], lw=1.1)
            ax.set_xlim(0, L)
            ax.set_ylim(0, max(top, 1.0))
            ax.set_yticks([0, round(max(top, 1.0) * 0.8, 1)])
            ax.tick_params(labelsize=7.5, length=2, labelbottom=(i == len(MARK_ORDER) - 1))
            ax.spines["right"].set_visible(False)
            ax.spines["top"].set_visible(False)
            if k > 0:
                ax.set_yticklabels([])
            else:
                ax.set_ylabel(ANAME[a], rotation=0, ha="right", va="center", fontsize=10, color=MARK_COL[a],
                              labelpad=10)
            if i == len(MARK_ORDER) - 1:
                ax.set_xlabel("Position (bp)", fontsize=10)
    _states(fig, 0.135, 0.935)
    save(fig, f"ex_marks_{short(gene)}")


def fig_mix(m, b, assays, locus, gene, assay, what):
    FW, FH = 10, 5.6
    fig = plt.figure(figsize=(FW, FH))
    title(fig, f"{gene} (chr19, held out): {ANAME[assay]}, both lines' reads, SMIF-mix ({what})")
    data = {c: cell_data(m, assays, "R1a-S", c, locus, assay) for c in CELLS}
    L = data[CELLS[0]][0].shape[1]
    xx = np.arange(L)
    ax = fig.add_axes([0.13, 0.62, 0.77, 0.24])
    for c in CELLS:
        ax.fill_between(xx, 0, bulk(b, c, locus, assay), color=S.CELL[c], alpha=0.2, lw=0)
    ax.plot(xx, mixture(b, locus, assay), color=S.MIX, lw=1.2, ls=(0, (3, 1.5)))
    for c in CELLS:
        ax.plot(xx, read_mean(data[c][0], data[c][2]), color=S.CELL[c], lw=2.0)
    ax.set_xlim(0, L)
    ax.set_ylim(0, None)
    ax.set_ylabel(f"{ANAME[assay]}\n(asinh FC)")
    ax.tick_params(labelbottom=False)
    fig.legend(handles=[Line2D([], [], color=S.CELL[CELLS[0]], lw=2, label="SMIF-mix, mean of HCT116 reads"),
                        Line2D([], [], color=S.CELL[CELLS[1]], lw=2, label="SMIF-mix, mean of MCF-7 reads"),
                        Patch(color="0.6", alpha=0.35, label="ENCODE, each line's own track"),
                        Line2D([], [], color=S.MIX, lw=1.2, ls=(0, (3, 1.5)), label="mixture track (the only label)")],
               loc="lower left", bbox_to_anchor=(0.13, 0.865), ncol=2, borderaxespad=0, handlelength=1.6)
    rows, cell_of = [], []
    for c in CELLS:
        mask, _, pred = data[c]
        o, _ = ranking(mask, pred)
        rows += [np.where(mask[f], pred[f], np.nan) for f in o]
        cell_of += [c] * len(o)
    hm = np.array(rows)
    ax2 = fig.add_axes([0.13, 0.1, 0.77, 0.49])
    im = ax2.imshow(hm, aspect="auto", cmap=cmap_(), vmin=0, vmax=np.nanpercentile(hm, 99), interpolation="nearest",
                    extent=(0, L, len(rows), 0))
    ax2.axhline(cell_of.count(CELLS[0]), color="white", lw=2)
    ax2.set_yticks([])
    ax2.set_xlabel("Position in window (bp)")
    start = 0
    for c in CELLS:
        n = cell_of.count(c)
        ax2.text(-0.01, start + n / 2, f"{S.CELL_NAME[c]}\n{n} reads", transform=ax2.get_yaxis_transform(),
                 ha="right", va="center", color=S.CELL[c], fontsize=11)
        start += n
    cax = fig.add_axes([0.91, 0.1, 0.012, 0.49])
    fig.colorbar(im, cax=cax).ax.tick_params(labelsize=9)
    save(fig, f"ex_mix_{gene.split()[-1]}_{assay}")


def fig_models(m, b, assays, locus, gene, assay, cell, what):
    data = {k: cell_data(m, assays, k, cell, locus, assay) for k in MODELS}
    mask = data["R1a-S"][0]
    L = mask.shape[1]
    xx = np.arange(L)
    o, _ = ranking(mask, data["R1a-S"][2])
    allv = np.concatenate([np.where(mask, data[k][2], np.nan).ravel() for k in MODELS])
    vmax = np.nanpercentile(allv, 99)
    fig = plt.figure(figsize=(10, 5.6))
    title(fig, f"{gene} (chr19, held out): {ANAME[assay]}, the same {len(o)} {S.CELL_NAME[cell]} reads under every "
               f"model (rows ranked by SMIF-mix)")
    W3, H2 = 0.25, 0.35
    pos = [(0.075 + j * (W3 + 0.045), 0.51 - i * (H2 + 0.08)) for i in range(2) for j in range(3)]
    ax = fig.add_axes([*pos[0], W3, H2])
    track = bulk(b, cell, locus, assay)
    ax.fill_between(xx, 0, track, color="0.6", alpha=0.35, lw=0, label="ENCODE")
    for k in MODELS:
        ax.plot(xx, read_mean(mask, data[k][2]), color=MCOL[k], lw=1.6 if k == "R1a-S" else 1.1,
                ls="-" if k != "Pair-S" else (0, (4, 1.5)), label=S.MODEL_NAME[k])
    ax.set_xlim(0, L)
    ax.set_ylim(0, max(np.nanmax(track), 0.5) * 1.6)
    ax.set_title("Mean over the reads vs ENCODE", fontsize=11.5)
    ax.tick_params(labelbottom=False)
    ax.set_ylabel(f"{ANAME[assay]} (asinh FC)")
    ax.legend(loc="upper left", ncol=3, fontsize=8, handlelength=1.3, columnspacing=0.8, borderaxespad=0.2,
              handletextpad=0.3)
    im = None
    for (x, y), k in zip(pos[1:], MODELS):
        axh = fig.add_axes([x, y, W3, H2])
        im = heat(axh, mask, data[k][2], o, vmax, cmap_())
        axh.set_yticks([])
        axh.set_title(S.MODEL_NAME[k], fontsize=11.5, color=MCOL[k] if k != "Pair-S" else "0.45",
                      fontweight="bold" if k == "R1a-S" else "normal")
        if y < 0.3:
            axh.set_xlabel("Position (bp)")
        else:
            axh.tick_params(labelbottom=False)
    cax = fig.add_axes([0.955, 0.08, 0.01, 0.78])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label(f"predicted {ANAME[assay]} per read", fontsize=10)
    cb.ax.tick_params(labelsize=9)
    save(fig, f"ex_models_{short(gene)}_{assay}")


def fig_models_reads(m, b, assays, locus, gene, assay, cell, what):
    data = {k: cell_data(m, assays, k, cell, locus, assay) for k in MODELS}
    mask, inp, _ = data["R1a-S"]
    L = mask.shape[1]
    xx = np.arange(L)
    ex = picks(mask, data["R1a-S"][2])
    track = bulk(b, cell, locus, assay)
    vmax = np.nanpercentile(np.concatenate([np.where(mask[ex], data[k][2][ex], np.nan).ravel() for k in MODELS]), 99.5)
    fig = plt.figure(figsize=(10, 5.6))
    title(fig, f"{gene} (chr19, held out): {ANAME[assay]} on three {S.CELL_NAME[cell]} reads, every model")
    w = 0.285
    for k, f in enumerate(ex):
        x0 = 0.075 + k * (w + 0.03)
        axf = fig.add_axes([x0, 0.7, w, 0.1])
        draw_read(axf, inp[f], mask[f], L)
        axf.set_title(["read a (SMIF-mix highest)", "read b (middle)", "read c (lowest)"][k], fontsize=11)
        axp = fig.add_axes([x0, 0.13, w, 0.54])
        axp.fill_between(xx, 0, track, color="0.6", alpha=0.3, lw=0)
        for mk in MODELS[::-1]:
            p = np.where(mask[f], data[mk][2][f], np.nan)
            axp.plot(xx, p, color=MCOL[mk], lw=2.0 if mk == "R1a-S" else 1.2,
                     ls="-" if mk != "Pair-S" else (0, (4, 1.5)), zorder=3 if mk == "R1a-S" else 2)
        axp.set_xlim(0, L)
        axp.set_ylim(0, max(vmax, np.nanmax(track)) * 1.08)
        axp.set_xlabel("Position (bp)")
        if k == 0:
            axp.set_ylabel(f"predicted {ANAME[assay]} on this read")
        else:
            axp.tick_params(labelleft=False)
    fig.legend(handles=[Line2D([], [], color=MCOL[mk], lw=1.8, ls="-" if mk != "Pair-S" else (0, (4, 1.5)),
                               label=S.MODEL_NAME[mk]) for mk in MODELS] +
               [Patch(color="0.6", alpha=0.35, label=f"ENCODE {S.CELL_NAME[cell]}")],
               loc="upper left", bbox_to_anchor=(0.075, 0.935), ncol=6, fontsize=9.5, handlelength=1.6,
               columnspacing=0.9, borderaxespad=0)
    _states(fig, 0.075, 0.875)
    save(fig, f"ex_models_reads_{short(gene)}_{assay}")


def main():
    m, b, assays = load()
    for locus, gene, assay, cell, what in SPECS:
        if cell is None:
            fig_mix(m, b, assays, locus, gene, assay, what)
            cell = "HCT116_200U"
        else:
            fig_single(m, b, assays, locus, gene, assay, cell, what)
            fig_marks(m, b, assays, locus, gene, cell, what)
        fig_models(m, b, assays, locus, gene, assay, cell, what)
        fig_models_reads(m, b, assays, locus, gene, assay, cell, what)
    for locus, gene, assay, cell, what in EXTRA_SINGLE:
        fig_single(m, b, assays, locus, gene, assay, cell, what)


if __name__ == "__main__":
    main()
