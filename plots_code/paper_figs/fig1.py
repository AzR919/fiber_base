"""Figure 1: the problem, the method, and one real locus.

  a  a mixed sample gives Fiber-seq reads (one per molecule; their cell of origin unknown) and one bulk track of the
     mixture; the question is the marks on each molecule
  b  SMIF: every read, with the reference, goes through the same per-read network; the reads' outputs are averaged
     (in fold-change units) and the average is compared with the bulk label
  c  one chr19 locus (held out), SMIF-mix (R1a-S seed 919, trained on the HCT116 + MCF-7 mixture only, never on
     either cell's own track). Two versions, each drawn entirely from its own locus (fig1_data.py LOCI):
       mix     a window near CCNP where both cells carry H3K4me3, in different places: each cell's fiber average
               against its own ENCODE track and the mixture's; every fiber of both cells; example fibers
       single  the NR2F6 promoter in HCT116: real and predicted bulk; every HCT116 fiber; fibers that differ

Data: reports/figures/paper_figs/data/fig1_locus_<version>.npz (fig1_data.py local) and fig1_bulk_<version>.npz
(fig1_data.py bulk, on nibi). Without the bulk file the ENCODE tracks are left out and marked as pending.

    python plots_code/paper_figs/fig1.py
Writes reports/figures/paper_figs/fig1_mix.{pdf,png} (panel c: the mixture, both cells) and fig1_single.{pdf,png}
(panel c: one cell, its real and predicted bulk and single fibers that differ).
"""
import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, FancyArrowPatch, Polygon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import style as S  # noqa: E402

S.apply()
DATA = "reports/figures/paper_figs/data"
CELLS = ["HCT116_200U", "MCF_7_200U"]
ASSAY = "h3k4me3"
L = 5000
W, H = S.FULL_W, 4.75


# ------------------------------------------------------------------------------------------------ data
def load(version):
    z = np.load(os.path.join(DATA, f"fig1_locus_{version}.npz"), allow_pickle=True)
    d = {"assays": list(z["assays"]), "gene": str(z["gene"])}
    for c in CELLS:
        d[c] = {"mask": z[f"{c}::mask"], "inputs": z[f"{c}::inputs"], "window": z[f"{c}::window"],
                "region": tuple(int(v) for v in z[f"{c}::region"]),
                "pred": {k: z[f"{c}::pred_{k}"].astype(float) for k in d["assays"]}}
    bp = os.path.join(DATA, f"fig1_bulk_{version}.npz")
    d["bulk"] = None
    if os.path.exists(bp):
        b = np.load(bp, allow_pickle=True)
        d["bulk"] = {c: {k: np.arcsinh(b[f"{c}::{k}"].astype(float)) for k in d["assays"]} for c in CELLS}
    return d


def fiber_avg(c):
    m, p = c["mask"], c["pred"][ASSAY]
    n = m.sum(0)
    return np.where(n >= 3, (p * m).sum(0) / np.maximum(n, 1), np.nan)


def central(c, f):
    """A fiber's mean prediction over its cell's region (the part of the window fibers are ranked on)."""
    b0, b1 = c["region"]
    m = c["mask"][f, b0:b1]
    return (c["pred"][ASSAY][f, b0:b1] * m).sum() / max(m.sum(), 1) if m.any() else np.nan


def spans_well(c, f):
    """How well the fiber's span covers the window on both sides of its cell's region (the worse side)."""
    b0, b1 = c["region"]
    m = c["mask"][f]
    left = m[:b0].mean() if b0 > 0 else 1.0
    right = m[b1:].mean() if b1 < L else 1.0
    return min(left, right)


def order(c):
    vals = np.array([central(c, f) for f in range(len(c["mask"]))])
    return np.argsort(-np.nan_to_num(vals, nan=-1)), vals


def pick(c, where):
    """A fiber near the top, middle or bottom of the central-bin ranking that spans the window well (by rule)."""
    o, vals = order(c)
    o = [f for f in o if np.isfinite(vals[f])]
    t = {"top": 0, "mid": len(o) // 2, "bottom": len(o) - 1}[where]
    return max(o, key=lambda f: spans_well(c, f) - 2.0 * abs(o.index(f) - t) / len(o))


def runs(x):
    d = np.diff(np.concatenate([[0], x.astype(int), [0]]))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


# ------------------------------------------------------------------------------------------------ drawing helpers
def ax_in(fig, x, y, w, h, **kw):
    """Axes at a position given in inches from the bottom-left corner."""
    return fig.add_axes([x / W, y / H, w / W, h / H], **kw)


def blank(ax, xlim=(0, 1), ylim=(0, 1)):
    ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.axis("off")


def draw_fiber(ax, inp, mask, y, x0=0, x1=L, h=0.32, x_off=0.0, x_scale=1.0, ticks=True, lw_line=0.5):
    """A Fiber-seq molecule as measured: its span as a line, nucleosomes (grey), accessible patches (green), and
    optionally m6A ticks (pink) and methylated CpGs (dark). Drawn in data units: position p -> x_off + (p - x0) * x_scale."""
    X = lambda p: x_off + (p - x0) * x_scale
    sl = slice(x0, x1)
    m = mask[sl]
    if not m.any():
        return
    s, e = np.where(m)[0][[0, -1]]
    ax.plot([X(x0 + s), X(x0 + e)], [y, y], color="0.25", lw=lw_line, solid_capstyle="butt", zorder=1)
    for a, b in runs((inp[2, sl] > 0) & m):              # accessible patches
        ax.add_patch(Rectangle((X(x0 + a), y - h * 0.32), (b - a) * x_scale, h * 0.64, color=S.FEATURE["MSP"],
                               lw=0, zorder=2))
    for a, b in runs((inp[3, sl] > 0) & m):              # nucleosomes
        ax.add_patch(FancyBboxPatch((X(x0 + a), y - h / 2), (b - a) * x_scale, h,
                                    boxstyle=f"round,pad=0,rounding_size={h * 0.45}", fc=S.FEATURE["nuc"],
                                    ec="none", zorder=3, mutation_aspect=1))
    if ticks:
        on = np.where((inp[0, sl] > 0) & m)[0]
        ax.vlines(X(x0 + on), y + h * 0.55, y + h * 0.95, color=S.FEATURE["m6A"], lw=0.25, zorder=4)
        cpg = np.where((inp[1, sl] > 0) & m)[0]
        ax.scatter(X(x0 + cpg), np.full(len(cpg), y - h * 0.8), s=1.2, color=S.FEATURE["CpG"], lw=0, zorder=4)


def arrow(ax, p0, p1, **kw):
    kw = {"arrowstyle": "-|>,head_length=2.2,head_width=1.2", "lw": 0.7, "color": "0.25", **kw}
    ax.add_patch(FancyArrowPatch(p0, p1, mutation_scale=1, shrinkA=0, shrinkB=0, **kw))


# ------------------------------------------------------------------------------------------------ panel a
def mixture_track(d):
    """The mixture's bulk track at an equal share, in asinh units (fold changes mix linearly)."""
    return np.arcsinh(0.5 * np.sinh(d["bulk"][CELLS[0]][ASSAY]) + 0.5 * np.sinh(d["bulk"][CELLS[1]][ASSAY]))


STATE_ITEMS = [("nucleosome", "nuc"), ("accessible patch", "MSP"), ("m6A (accessible base)", "m6A"),
               ("methylated CpG", "CpG")]


def state_glyph(ax, key, x, yy, h=0.06, gw=0.11):
    """One of draw_fiber's glyphs, gw wide, centred on height yy (axes in inches)."""
    if key == "nuc":
        ax.add_patch(FancyBboxPatch((x, yy - h / 2), gw, h, boxstyle=f"round,pad=0,rounding_size={h * 0.45}",
                                    fc=S.FEATURE["nuc"], ec="none"))
    elif key == "MSP":
        ax.add_patch(Rectangle((x, yy - h * 0.32), gw, h * 0.64, color=S.FEATURE["MSP"], lw=0))
    elif key == "m6A":
        ax.vlines(x + np.linspace(0.01, gw - 0.01, 5), yy - h * 0.45, yy + h * 0.45, color=S.FEATURE["m6A"], lw=0.35)
    else:
        ax.scatter(x + np.linspace(0.02, gw - 0.02, 3), [yy] * 3, s=2.0, color=S.FEATURE["CpG"], lw=0)


def states_legend(ax, x, y, keys, dy=0.105):
    """Vertical legend of what Fiber-seq measures on a molecule, in the glyphs draw_fiber uses."""
    for i, (name, key) in enumerate([it for it in STATE_ITEMS if it[1] in keys]):
        state_glyph(ax, key, x, y - i * dy)
        ax.text(x + 0.15, y - i * dy, name, va="center", fontsize=S.FS_SMALL)


def states_legend_row(fig, x, y, w, h=0.12, gap=0.14):
    """The same legend in one row, right-aligned in an axes at (x, y) inches, w inches wide."""
    ax = ax_in(fig, x, y, w, h)
    blank(ax, (0, w), (0, h))
    r = fig.canvas.get_renderer()
    items = [("m6A" if k == "m6A" else n, k) for n, k in STATE_ITEMS]
    widths = []
    for name, key in items:
        tx = ax.text(0, 0, name, fontsize=S.FS_SMALL)
        widths.append(0.15 + tx.get_window_extent(r).width / fig.dpi)
        tx.remove()
    xx = w - sum(widths) - gap * (len(items) - 1)
    for (name, key), wd in zip(items, widths):
        state_glyph(ax, key, xx, h / 2)
        ax.text(xx + 0.15, h / 2, name, va="center", fontsize=S.FS_SMALL)
        xx += wd + gap


def panel_a(fig, d):
    x0, y0, w, h = 0.05, 2.55, 2.6, 2.05
    ax = ax_in(fig, x0, y0, w, h)
    blank(ax, (0, w), (0, h))
    rng = np.random.default_rng(3)
    # the sample: cells of two types, mixed
    ax.text(0.39, 1.62, "Mixed sample", ha="center", va="bottom", fontsize=S.FS)
    ax.add_patch(FancyBboxPatch((0.08, 0.74), 0.62, 0.8, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc="#f6f6f6", ec="0.6", lw=0.5))
    gx, gy = np.meshgrid(np.linspace(0.18, 0.60, 4), np.linspace(0.85, 1.43, 4))   # jittered 4 x 4 grid
    pts = np.c_[gx.ravel(), gy.ravel()] + rng.uniform(-0.025, 0.025, (16, 2))
    for p, t in zip(pts, rng.permutation([0] * 8 + [1] * 8)):
        ax.add_patch(Circle(p, 0.055, fc=S.CELL[CELLS[t]], ec="white", lw=0.4, alpha=0.9))
    for i, c in enumerate(CELLS):
        ax.add_patch(Circle((0.13 + 0.42 * i, 0.6), 0.033, fc=S.CELL[c], ec="none", alpha=0.9))
        ax.text(0.19 + 0.42 * i, 0.6, S.CELL_NAME[c], va="center", fontsize=S.FS_SMALL)
    states_legend(ax, 0.1, 0.4, {"nuc", "MSP"})      # the glyphs used in a and b; all four in c

    # Fiber-seq: real molecules of both cells, drawn without their cell of origin
    fx0, fw = 1.07, 1.5
    fx1 = fx0 + fw
    crop0, crop1 = 1500, 3500
    ax.text(fx0, 1.93, "Fiber-seq: one read per molecule", fontsize=S.FS, va="bottom")
    picks = [("HCT116_200U", "top"), ("MCF_7_200U", "mid"), ("HCT116_200U", "bottom"), ("MCF_7_200U", "top"),
             ("HCT116_200U", "mid")]
    for i, (c, where) in enumerate(picks):
        f = pick(d[c], where)
        draw_fiber(ax, d[c]["inputs"][f], d[c]["mask"][f], 1.79 - 0.165 * i, crop0, crop1, h=0.085,
                   x_off=fx0, x_scale=fw / (crop1 - crop0), ticks=False, lw_line=0.4)
    ax.text(fx0, 1.01, "cell of origin of each read: unknown", fontsize=S.FS_SMALL, color="0.4", va="top")
    ax.text(fx0, 0.9, "H3K4me3, CTCF, ... on each molecule?", fontsize=S.FS_SMALL, color=S.ACCENT,
            fontweight="bold", va="top")
    # bulk ChIP-seq: one track for the mixture
    ax.text(fx0, 0.62, "Bulk ChIP-seq: one track for the mixture", fontsize=S.FS, va="bottom")
    xx = np.linspace(fx0, fx1, crop1 - crop0)
    if d["bulk"] is not None:
        yv = mixture_track(d)[crop0:crop1]
        yv = 0.08 + 0.42 * yv / max(yv.max(), 1e-6)
        ax.fill_between(xx, 0.08, yv, color=str(S.BULK_FILL), lw=0)
        ax.plot(xx, yv, color=S.MIX, lw=0.6)
    else:
        ax.text(fx0 + fw / 2, 0.3, "[mixture H3K4me3 track: pending nibi]", ha="center", fontsize=S.FS_SMALL,
                color="red")
    ax.plot([fx0, fx1], [0.08, 0.08], color="0.5", lw=0.4)
    arrow(ax, (0.76, 1.3), (1.02, 1.55))
    arrow(ax, (0.76, 1.0), (1.02, 0.45))
    S.panel_letter(fig, 0.004, 1 - 0.05 / H, "a")


# ------------------------------------------------------------------------------------------------ panel b
def unet_glyph(ax, x, y, w, h, fc="#e8eef6", ec="0.35"):
    """A small U-Net + transformer glyph: encoder narrowing, transformer box, decoder widening."""
    q = w / 5
    enc = Polygon([(x, y), (x + 2 * q, y + h * 0.3), (x + 2 * q, y + h * 0.7), (x, y + h)], closed=True, fc=fc,
                  ec=ec, lw=0.5)
    dec = Polygon([(x + 3 * q, y + h * 0.3), (x + w, y), (x + w, y + h), (x + 3 * q, y + h * 0.7)], closed=True,
                  fc=fc, ec=ec, lw=0.5)
    tf = FancyBboxPatch((x + 2 * q + 0.01, y + h * 0.32), q - 0.02, h * 0.36,
                        boxstyle="round,pad=0,rounding_size=0.015", fc="#cfdcec", ec=ec, lw=0.5)
    for p in (enc, dec, tf):
        ax.add_patch(p)


def vdots(ax, x, y, gap=0.045, s=1.6):
    ax.scatter([x] * 3, [y + gap, y, y - gap], s=s, color="0.45", lw=0)


def panel_b(fig, d):
    x0, y0, w, h = 2.78, 2.55, 4.25, 2.05
    ax = ax_in(fig, x0, y0, w, h)
    blank(ax, (0, w), (0, h))
    crop0, crop1 = 1200, 3800
    reads = [(CELLS[0], pick(d[CELLS[0]], "top")), (CELLS[1], pick(d[CELLS[1]], "mid")),
             (CELLS[0], pick(d[CELLS[0]], "bottom"))]
    ys = [1.62, 1.25, 0.88]
    hy = 1.95
    rx0, rw = 0.02, 0.86
    ax.text(rx0, hy, "Reads + reference", fontsize=S.FS, va="bottom")
    for (c, f), y in zip(reads, ys):
        draw_fiber(ax, d[c]["inputs"][f], d[c]["mask"][f], y, crop0, crop1, h=0.09, x_off=rx0,
                   x_scale=rw / (crop1 - crop0), ticks=False, lw_line=0.4)
    vdots(ax, rx0 + rw / 2, 0.66)
    rng = np.random.default_rng(0)                           # the reference, as a strip of bases
    base_col = {"A": "#8cc68c", "C": "#8ca6e0", "G": "#e6c97a", "T": "#e09a9a"}
    nb = 36
    for i, b in enumerate(rng.choice(list("ACGT"), nb)):
        ax.add_patch(Rectangle((rx0 + i * rw / nb, 0.36), rw / nb, 0.08, color=base_col[b], lw=0))
    ax.text(rx0 + rw / 2, 0.3, "reference sequence (shared)", ha="center", va="top", fontsize=S.FS_SMALL,
            color="0.4")

    # the per-read network, applied to every read with the same weights
    nx, nw, nh = 1.15, 0.74, 0.28
    for y in ys:
        unet_glyph(ax, nx, y - nh / 2, nw, nh)
        arrow(ax, (rx0 + rw + 0.04, y), (nx - 0.04, y))
    vdots(ax, nx + nw / 2, 0.66)
    ax.text(nx + nw / 2, hy, "Per-read network", ha="center", va="bottom", fontsize=S.FS)
    ax.text(nx + nw / 2, 0.52, "same weights for\nevery read; nothing\npasses between reads", ha="center",
            va="top", fontsize=S.FS_SMALL, color="0.4")
    arrow(ax, (rx0 + rw + 0.02, 0.4), (nx - 0.02, ys[-1] - 0.1), connectionstyle="arc3,rad=0.2", color="0.55",
          lw=0.5)

    # per-read outputs: H3K4me3 drawn as a track; the cards stacked behind it are the other 7 assays
    ox, ow, oh = 2.14, 0.62, 0.25
    card, ncard = 0.028, 2                              # offset of each card behind, and how many
    ax.text(ox + ow / 2, hy, "Per-read output", ha="center", va="bottom", fontsize=S.FS)
    ax.text(ox + ow / 2, hy - 0.03, "H3K4me3 shown", ha="center", va="top", fontsize=S.FS_SMALL, color="0.4")
    top = max(np.percentile(d[c]["pred"][ASSAY], 99.5) for c in CELLS)
    xs = np.linspace(ox + 0.02, ox + ow - 0.02, crop1 - crop0)
    for (c, f), y in zip(reads, ys):
        arrow(ax, (nx + nw + 0.04, y), (ox - 0.04, y))
        for k in range(ncard, 0, -1):
            ax.add_patch(Rectangle((ox + k * card, y - oh / 2 + k * card), ow, oh, fc="white", ec="0.65", lw=0.4,
                                   zorder=1 + (ncard - k) * 0.1))
        ax.add_patch(Rectangle((ox, y - oh / 2), ow, oh, fc="white", ec="0.3", lw=0.5, zorder=2))
        v = np.clip(d[c]["pred"][ASSAY][f, crop0:crop1] / top, 0, 1)
        v = np.where(d[c]["mask"][f, crop0:crop1], v, np.nan)
        y0, yh = y - oh / 2 + 0.025, oh - 0.05
        ax.fill_between(xs, y0, y0 + yh * np.nan_to_num(v), where=np.isfinite(v), color=S.PRED, alpha=0.25, lw=0,
                        zorder=3)
        ax.plot(xs, y0 + yh * v, color=S.PRED, lw=0.6, zorder=3)
    vdots(ax, ox + ow / 2, 0.66)
    ax.text(ox + ow / 2 + card, 0.52, "+ 7 more assays per read\n(ATAC, CTCF and 5 histone\nmarks), predicted together",
            ha="center", va="top", fontsize=S.FS_SMALL, color="0.4")

    # average over reads, compared with the bulk label
    gx, gy, gr = 3.2, 1.25, 0.1
    ax.text(gx, hy, "Average", ha="center", va="bottom", fontsize=S.FS)
    ax.add_patch(Circle((gx, gy), gr, fc="white", ec="0.3", lw=0.6))
    ax.text(gx, gy, "avg", ha="center", va="center", fontsize=S.FS_SMALL)
    for y in ys:
        ex0 = ox + ow + ncard * card + 0.03
        v = np.array([gx - ex0, gy - y]); v /= np.hypot(*v)
        arrow(ax, (ex0, y), (gx - v[0] * (gr + 0.02), gy - v[1] * (gr + 0.02)), color="0.45", lw=0.5)
    ax.text(gx, hy - 0.03, "over reads,\nin fold change", ha="center", va="top", fontsize=S.FS_SMALL,
            color="0.4")
    # loss
    lx, ly, lw_, lh = 3.5, 0.98, 0.72, 0.56
    ax.text(lx + lw_ / 2, hy, "Loss", ha="center", va="bottom", fontsize=S.FS)
    arrow(ax, (gx + gr + 0.02, gy), (lx - 0.03, gy))
    ax.add_patch(FancyBboxPatch((lx, ly), lw_, lh, boxstyle="round,pad=0.01,rounding_size=0.04", fc="white",
                                ec="0.6", lw=0.5))
    a = np.arcsinh(0.5 * np.sinh(np.nan_to_num(fiber_avg(d[CELLS[0]]))) +
                   0.5 * np.sinh(np.nan_to_num(fiber_avg(d[CELLS[1]]))))[crop0:crop1]
    xx2 = np.linspace(lx + 0.04, lx + lw_ - 0.04, crop1 - crop0)
    top = max(a.max(), mixture_track(d)[crop0:crop1].max() if d["bulk"] is not None else 0)
    sc = lambda v: ly + 0.07 + 0.4 * v / top
    if d["bulk"] is not None:
        ax.fill_between(xx2, ly + 0.07, sc(mixture_track(d)[crop0:crop1]), color=str(S.BULK_FILL), lw=0)
    ax.plot(xx2, sc(a), color=S.PRED, lw=0.6)
    ax.text(lx + lw_ / 2, ly - 0.05, "squared error:\naverage vs bulk label", ha="center", va="top",
            fontsize=S.FS_SMALL)
    ax.text(lx + lw_, 0.1, "label: the mixture's track (SMIF-mix)\nor the cell's own track (SMIF-own)",
            ha="right", va="bottom", fontsize=S.FS_SMALL, color="0.4")
    S.panel_letter(fig, x0 / W - 0.012, 1 - 0.05 / H, "b")


# ------------------------------------------------------------------------------------------------ panel c
VERSIONS = {
    # mixture focus: both cells' fibers; their averages against each cell's own track and the mixture's track
    "mix": {"cells": ["HCT116_200U", "MCF_7_200U"],
            "examples": [("HCT116_200U", "top"), ("MCF_7_200U", "top"), ("HCT116_200U", "bottom")],
            "title": "Near {gene}, {loc} (held-out chromosome): HCT116 and MCF-7 marked in different places.  "
                     "SMIF-mix, trained on the mixture only.",
            "where": "in its cell's marked region"},
    # single-cell focus: one cell's real and predicted bulk, then single fibers that differ
    "single": {"cells": ["HCT116_200U"],
               "examples": [("HCT116_200U", "top"), ("HCT116_200U", "mid"), ("HCT116_200U", "bottom")],
               "title": "{gene} promoter in HCT116, {loc} (held-out chromosome).  SMIF-mix, trained on the HCT116 "
                        "+ MCF-7 mixture only.",
               "where": "at the promoter"},
}
RANK_LABEL = {"top": "highest", "mid": "middle", "bottom": "lowest"}


def panel_c(fig, d, version):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    v = VERSIONS[version]
    cells = v["cells"]
    cx, cw = 0.42, 3.15
    xx = np.arange(L)
    win = d[CELLS[0]]["window"]
    title_y = 2.33
    loc = f"{win[0]}:{int(win[1]):,}–{int(win[2]):,}"
    fig.text(cx / W, title_y / H, v["title"].format(loc=loc, gene=d["gene"]), fontsize=S.FS, va="bottom")
    S.panel_letter(fig, 0.004, title_y / H + 0.035, "c")

    # c1: bulk, real and predicted
    ax = ax_in(fig, cx, 1.55, cw, 0.62)
    handles = []
    if d["bulk"] is not None:
        for c in cells:
            ax.fill_between(xx, 0, d["bulk"][c][ASSAY], color=S.CELL[c], alpha=0.18, lw=0)
        if version == "mix":
            ax.plot(xx, mixture_track(d), color=S.MIX, lw=0.7, ls=(0, (2.5, 1.2)))
            handles += [Patch(color="0.6", alpha=0.35, label="ENCODE, each cell's own track"),
                        Line2D([], [], color=S.MIX, lw=0.7, ls=(0, (2.5, 1.2)), label="the mixture's track")]
        else:
            handles.append(Patch(color=S.CELL[cells[0]], alpha=0.25, label=f"ENCODE ({S.CELL_NAME[cells[0]]})"))
    for c in cells:
        ax.plot(xx, fiber_avg(d[c]), color=S.CELL[c], lw=0.9)
    lab = ("SMIF-mix, average over a cell's fibers" if version == "mix"
           else f"SMIF-mix, average over the {S.CELL_NAME[cells[0]]} fibers")
    handles.insert(0, Line2D([], [], color="0.3" if version == "mix" else S.CELL[cells[0]], lw=0.9, label=lab))
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(cx / W, 2.17 / H), ncol=len(handles),
               fontsize=S.FS_SMALL, handlelength=1.6, columnspacing=1.2, borderaxespad=0, borderpad=0.1)
    ax.set_xlim(0, L); ax.set_ylim(0, 5.6)
    ax.set_ylabel("H3K4me3\n(asinh FC)")
    ax.tick_params(labelbottom=False)
    regions = {d[c]["region"] for c in cells}
    for r in regions:                                    # where each cell's fibers are ranked
        ax.axvspan(*r, color="0.5", alpha=0.07, lw=0)

    # c2: every fiber's prediction, grouped by cell (the model is never told the cell)
    ax2 = ax_in(fig, cx, 0.28, cw, 1.17)
    rows, cell_of = [], []
    for c in cells:
        o, _ = order(d[c])
        for f in o:
            rows.append(np.where(d[c]["mask"][f], d[c]["pred"][ASSAY][f], np.nan))
            cell_of.append(c)
    heat = np.array(rows)
    cmap = plt.get_cmap(S.HEAT_CMAP).copy(); cmap.set_bad("0.86")
    im = ax2.imshow(heat, aspect="auto", cmap=cmap, vmin=0, vmax=np.nanpercentile(heat, 99),
                    interpolation="nearest", extent=(0, L, len(rows), 0))
    ax2.set_xlim(0, L)
    if len(cells) > 1:
        ax2.axhline(cell_of.count(cells[0]), color="white", lw=1.2)
    ax2.set_yticks([])
    ax2.spines["left"].set_visible(False)
    strip = ax_in(fig, cx - 0.07, 0.28, 0.05, 1.17)
    strip.imshow(np.array([[cells.index(c)] for c in cell_of]), aspect="auto", vmin=0, vmax=max(len(cells) - 1, 1),
                 cmap=plt.matplotlib.colors.ListedColormap([S.CELL[c] for c in cells] * (2 if len(cells) == 1 else 1)),
                 extent=(0, 1, len(rows), 0), interpolation="nearest")
    strip.axis("off")
    start = 0
    for c in cells:
        n = cell_of.count(c)
        mid = start + n / 2
        fig.text((cx - 0.1) / W, (0.28 + 1.17 * (1 - mid / len(rows))) / H,
                 f"{S.CELL_NAME[c]}\n{n} fibers", ha="right", va="center", fontsize=S.FS_SMALL, color=S.CELL[c])
        start += n
    ax2.set_xlabel("Position in window (bp)")
    cax = ax_in(fig, cx + cw + 0.04, 0.28, 0.05, 1.17)
    cb = fig.colorbar(im, cax=cax)
    cb.outline.set_linewidth(S.LW); cb.ax.tick_params(labelsize=S.FS_SMALL, width=S.LW, length=1.5)
    cb.set_label("predicted H3K4me3", fontsize=S.FS_SMALL, labelpad=2)

    # c3: example fibers: what was measured, and what SMIF predicts on that one molecule
    ex_x, ex_w = 4.15, 2.85
    y_top, row_h = 2.13, 0.61
    states_legend_row(fig, ex_x, 2.155, ex_w)      # the example fibers are the first with m6A and CpG drawn
    for i, (c, where) in enumerate(v["examples"]):
        f = pick(d[c], where)
        yb = y_top - (i + 1) * row_h
        axf = ax_in(fig, ex_x, yb + row_h * 0.52, ex_w, row_h * 0.36)
        blank(axf, (0, L), (-0.6, 0.6))
        draw_fiber(axf, d[c]["inputs"][f], d[c]["mask"][f], 0, h=0.55, lw_line=0.4)
        axp = ax_in(fig, ex_x, yb + 0.08, ex_w, row_h * 0.42)
        p = np.where(d[c]["mask"][f], d[c]["pred"][ASSAY][f], np.nan)
        axp.fill_between(xx, 0, np.nan_to_num(p), color=S.CELL[c], alpha=0.2, lw=0)
        axp.plot(xx, p, color=S.CELL[c], lw=0.8)
        if d["bulk"] is not None:
            axp.plot(xx, d["bulk"][c][ASSAY], color="0.2", lw=0.5, ls=(0, (2, 1)))
        axp.set_xlim(0, L); axp.set_ylim(0, 5.6)
        axp.set_yticks([0, 5])
        axp.tick_params(labelbottom=(i == len(v["examples"]) - 1))
        axf.text(0, 0.95, f"{S.CELL_NAME[c]} fiber, {RANK_LABEL[where]} predicted H3K4me3 {v['where']}",
                 fontsize=S.FS_SMALL, va="bottom", color=S.CELL[c], transform=axf.get_xaxis_transform())
    if d["bulk"] is not None:      # below the example fibers (their x-axis is the heatmap's, labelled there)
        fig.legend(handles=[Line2D([], [], color=S.CELL[v["examples"][0][0]], lw=0.8, label="SMIF-mix, this fiber"),
                            Line2D([], [], color="0.2", lw=0.5, ls=(0, (2, 1)),
                                   label="ENCODE bulk (the same value for every fiber)")],
                   loc="lower left", bbox_to_anchor=(ex_x / W, 0.0), ncol=2, fontsize=S.FS_SMALL, handlelength=1.6,
                   columnspacing=1.2, borderaxespad=0, borderpad=0.1)


def main():
    for version in VERSIONS:
        if not os.path.exists(os.path.join(DATA, f"fig1_locus_{version}.npz")):
            print(f"skip {version}: no data (run fig1_data.py local {version})")
            continue
        d = load(version)
        fig = plt.figure(figsize=(W, H))
        panel_a(fig, d)
        panel_b(fig, d)
        panel_c(fig, d, version)
        S.save(fig, f"fig1_{version}")
        plt.close(fig)
        print(f"wrote reports/figures/paper_figs/fig1_{version}.{{pdf,png}}" +
              ("" if d["bulk"] is not None else "  (ENCODE tracks pending: run fig1_data.py bulk)"))


if __name__ == "__main__":
    main()
