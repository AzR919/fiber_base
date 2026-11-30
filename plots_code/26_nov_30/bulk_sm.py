"""Bulk deconvolved into single molecules, in the layout of the Oct 30 single-molecule figures
(26_oct_30/single_molecule_dev5.py): one locus, one cell, two assays as columns; per column
  top       the cell's ENCODE bulk track (grey) and SMIF's average over the cell's fibers (blue)
  heatmap   every fiber's predicted track, fibers sorted by their prediction over the central 1 kb (the bin the locus
            was picked on)
  fibers    N_FIB example fibers: the fiber's measured input (m6A, CpG, MSP, nucleosome) and its predicted track as a
            line, with the cell's bulk as a dashed reference (what one bulk value per position gives every fiber)
SMIF = R1a-S seed 919, trained on the HCT116 + MCF-7 mixture only (never on either cell's own track). Example fibers
are picked by rule, not by eye: spread over the ranking (top, middle, bottom), each the fiber near its target rank
that best spans the window on both sides of the central bin (as in single_molecule_dev5.choose_fibers). Separate from
the sealed test: it only reuses its trained model, cells and chromosome after scoring.

Input: the per-bp arrays of molecules_bulk.sh (results/*_molecules_SEALED_R1A_data38*_loci_bulk/) and the loci of
bulk_loci_select.py (plots/26_nov_30/bulk/selection_bulk.tsv). Runs on the login node (plotting only, ~1 min).

    python plots_code/26_nov_30/bulk_sm.py
Writes plots/26_nov_30/bulk_sm/<category>_<gene>_<cell>.{png,pdf}.
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import pyBigWig

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from utils import load_cell_assays, load_metapaths  # noqa: E402

OUT = "plots/26_nov_30/bulk_sm"
SEL = "plots/26_nov_30/bulk/selection_bulk.tsv"
CELLS = {"HCT116_200U": "HCT116", "MCF_7_200U": "MCF-7"}
PAIRS = {"promoter_shared": ("h3k4me3", "h3k27ac"), "active_HCT116": ("h3k4me3", "h3k27ac"),
         "active_MCF7": ("h3k4me3", "h3k27ac"), "enhancer": ("h3k4me1", "h3k27ac"),
         "gene_body": ("h3k36me3", "h3k9me3"), "polycomb": ("h3k27me3", "h3k4me3"),
         "heterochromatin": ("h3k9me3", "h3k36me3")}
CAT = {"promoter_shared": "active promoter in both cells", "active_HCT116": "active in HCT116 only",
       "active_MCF7": "active in MCF-7 only", "enhancer": "enhancer", "gene_body": "transcribed gene body",
       "polycomb": "Polycomb", "heterochromatin": "heterochromatin (ZNF cluster)"}
N_FIB, RANK_WEIGHT, BIN = 3, 3.0, 1000

FS_SUPTITLE, FS_TITLE, FS_LABEL, FS_TICK, FS_LEGEND, FS_FIBER_TITLE = 26, 22, 17, 14, 16, 15
COL_WIDTH, DPI = 13, 150
plt.rcParams.update({"xtick.labelsize": FS_TICK, "ytick.labelsize": FS_TICK, "legend.fontsize": FS_LEGEND,
                     "axes.labelsize": FS_LABEL})
FEATURES = [("m6A", "black"), ("CpG (5mC)", "purple"), ("MSP (accessible)", "blue"), ("Nucleosome", "green")]
UNMETHYLATED_COLOR = "lightslategrey"
MODEL_COLOR, TARGET_COLOR, BIN_COLOR = "#2a78d6", "0.55", "#f2c94c"
LAB = {"atac": "ATAC", "h3k4me3": "H3K4me3", "h3k27ac": "H3K27ac", "h3k27me3": "H3K27me3", "h3k4me1": "H3K4me1",
       "h3k36me3": "H3K36me3", "h3k9me3": "H3K9me3", "ctcf": "CTCF"}
_BW = {}


def bulk_track(sample, assay, chrom, start, end):
    if (sample, assay) not in _BW:
        m = load_metapaths("configs/metapaths.yaml")
        _BW[(sample, assay)] = pyBigWig.open(load_cell_assays(m["cell_types"][sample])[assay])
    v = np.nan_to_num(np.asarray(_BW[(sample, assay)].values(chrom, start, end, numpy=True), dtype=np.float64))
    return np.arcsinh(v)


def load(sample):
    d = sorted(glob.glob("results/*_molecules_SEALED_R1A_data38_mix_bal_HCT116_MCF_7_200U_*_loci_bulk"))[-1]
    z = np.load(os.path.join(d, f"arrays_{sample}.npz"), allow_pickle=True)
    assays = list(json.load(open(os.path.join(d, "run.json")))["assays"])
    out = {}
    for k in z.files:
        name, field = k.split("::")
        out.setdefault(name, {})[field] = z[k]
    return out, assays


def render_inputs(ax, inp, L):
    """The fiber's input channels, one row each (m6A / CpG as ticks, MSP / nucleosome as bars). inp: (>=4, L)."""
    for k, (name, color) in enumerate(FEATURES):
        feat = inp[k]
        if k < 2:
            off = np.where(feat < -0.5)[0]
            if len(off):
                ax.scatter(off, np.full_like(off, -k), marker="|", color=UNMETHYLATED_COLOR, s=12, alpha=0.35, lw=0.6)
            on = np.where(feat > 0.5)[0]
            if len(on):
                ax.scatter(on, np.full_like(on, -k), marker="|", color=color, s=20, alpha=0.85, lw=1.0)
        else:
            dd = np.diff((feat > 0.5).astype(float), prepend=0.0, append=0.0)
            for s, e in zip(np.where(dd == 1)[0], np.where(dd == -1)[0]):
                ax.axhspan(-k - 0.35, -k + 0.35, xmin=s / L, xmax=e / L, color=color, alpha=0.5, lw=0)
    ax.set_ylim(-len(FEATURES) + 0.5, 0.5)
    ax.set_yticks([])


def choose_fibers(pf, mask, b0, b1):
    """Fibers sorted by their mean prediction over [b0, b1) (covering fibers first), and N_FIB examples spread over
    that ranking, each the one near its target rank that best spans the window on both sides of the bin."""
    n, L = mask.shape
    cov = mask[:, b0:b1].sum(1)
    with np.errstate(invalid="ignore"):
        fm = np.where(cov > 0, (pf[:, b0:b1] * mask[:, b0:b1]).sum(1) / np.maximum(cov, 1), np.nan)
        own = (pf * mask).sum(1) / np.maximum(mask.sum(1), 1)
    present = np.where(mask.sum(1) > 0)[0]
    covering = sorted([f for f in present if np.isfinite(fm[f])], key=lambda f: -fm[f])
    order = covering + sorted([f for f in present if not np.isfinite(fm[f])], key=lambda f: -own[f])
    centred = np.minimum(mask[:, :b0].sum(1) / max(b0, 1), mask[:, b1:].sum(1) / max(L - b1, 1))
    m, picks = len(covering), []
    for t in np.linspace(0, m - 1, min(N_FIB, m)):
        free = [i for i in range(m) if covering[i] not in picks]
        i = max(free, key=lambda i: centred[covering[i]] - RANK_WEIGHT * abs(i - t) / max(m - 1, 1))
        picks.append(covering[i])
    return order, sorted(picks, key=covering.index), m


def figure(a, assays, sample, s):
    cell = CELLS[sample]
    pair = PAIRS[s["category"]]
    mask = a["mask"].astype(bool)
    L = mask.shape[1]
    chrom, ws, _ = a["window"]
    ws = int(ws)
    b0, b1 = L // 2 - BIN // 2, L // 2 + BIN // 2
    x = np.arange(L)
    preds = {k: a["pred"][:, assays.index(k), :].astype(float) for k in pair}
    order, picks, n_cov = choose_fibers(preds[pair[0]], mask, b0, b1)
    if not picks:
        return False
    rank = {f: i for i, f in enumerate(order)}
    n = len(picks)
    H = 8.3 + 2.6 * n
    fig = plt.figure(figsize=(COL_WIDTH * 2, H))
    fig.subplots_adjust(top=1 - 3.2 / H, bottom=0.05, left=0.06, right=0.95)
    # two lines, so long gene ids never run off the figure
    fig.suptitle(f"{cell}: {s['gene']}, {CAT[s['category']]}", fontsize=FS_SUPTITLE, fontweight="bold", y=0.997)
    fig.text(0.5, 1 - 0.95 / H, f"{chrom}:{ws:,}-{ws + L:,}   SMIF, trained on the HCT116 + MCF-7 mixture only",
             ha="center", va="top", fontsize=FS_TITLE - 4, color="0.25")
    gs = gridspec.GridSpec(2 + n, 2, figure=fig, hspace=0.55, wspace=0.2, height_ratios=[1.5, 2.0] + [1.1] * n)
    cmap = plt.get_cmap("magma").copy()
    cmap.set_bad("0.93")
    for col, k in enumerate(pair):
        pf = preds[k]
        bulk = bulk_track(sample, k, chrom, ws, ws + L)
        cnt = mask.sum(0)
        avg = np.where(cnt >= 3, (pf * mask).sum(0) / np.maximum(cnt, 1), np.nan)
        ok = np.isfinite(avg)
        r = float(np.corrcoef(avg[ok], bulk[ok])[0, 1]) if ok.sum() > 10 else np.nan

        ax_b = fig.add_subplot(gs[0, col])
        ax_b.axvspan(b0, b1, color=BIN_COLOR, alpha=0.25, lw=0)
        ax_b.fill_between(x, 0, bulk, color=TARGET_COLOR, alpha=0.45, lw=0)
        ax_b.plot(x, avg, color=MODEL_COLOR, lw=2.8)
        ax_b.set_xlim(0, L); ax_b.set_ylim(bottom=0)
        ax_b.set_ylabel("asinh FC", fontweight="bold")
        ax_b.set_title(LAB[k], fontsize=FS_TITLE, fontweight="bold", loc="left", pad=8)
        ax_b.text(1.0, 1.02, f"r (fiber average vs ENCODE) = {r:.2f}", transform=ax_b.transAxes, ha="right",
                  va="bottom", fontsize=FS_TICK, color="0.3")
        ax_b.tick_params(labelbottom=False)

        ax_h = fig.add_subplot(gs[1, col], sharex=ax_b)
        heat = np.where(mask, pf, np.nan)[order]
        vmax = np.nanpercentile(heat, 99) if np.isfinite(heat).any() else 1.0
        im = ax_h.imshow(heat, aspect="auto", cmap=cmap, vmin=0, vmax=max(vmax, 0.5), interpolation="nearest",
                         extent=(0, L, len(order), 0))
        ax_h.axvline(b0, color=BIN_COLOR, lw=1.2); ax_h.axvline(b1, color=BIN_COLOR, lw=1.2)
        ax_h.set_yticks([rank[f] + 0.5 for f in picks])
        ax_h.set_yticklabels([f"#{f}" for f in picks], fontsize=FS_TICK - 2)
        if col == 0:                                  # same fibers, same order in both columns
            ax_h.set_ylabel(f"{len(order)} fibers\n(sorted by central bin, {LAB[pair[0]]})", fontweight="bold")
        cax = ax_h.inset_axes([1.01, 0, 0.015, 1])
        fig.colorbar(im, cax=cax).ax.tick_params(labelsize=FS_TICK - 2)
        ax_h.tick_params(labelbottom=False)

        ymax = max(1.0, float(np.nanmax(bulk)), max(float(np.nanmax(np.where(mask[f], pf[f], np.nan))) for f in picks)) * 1.08
        for i, f in enumerate(picks):
            sub = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[2 + i, col], hspace=0.0, height_ratios=[1, 1.3])
            ax_in = fig.add_subplot(sub[0, 0], sharex=ax_b)
            render_inputs(ax_in, np.where(mask[f], a["inputs"][f], 0), L)
            ax_in.set_title(f"Fiber #{f}  (rank {rank[f] + 1} of {n_cov} covering the central bin)",
                            fontsize=FS_FIBER_TITLE, fontweight="bold", loc="left", pad=3)
            ax_in.tick_params(labelbottom=False)
            ax_p = fig.add_subplot(sub[1, 0], sharex=ax_b)
            ax_p.axvspan(b0, b1, color=BIN_COLOR, alpha=0.2, lw=0)
            y = np.where(mask[f], pf[f], np.nan)
            ax_p.plot(x, bulk, color="black", ls="--", lw=1.4)
            ax_p.fill_between(x, 0, y, color=MODEL_COLOR, alpha=0.2, lw=0)
            ax_p.plot(x, y, color=MODEL_COLOR, lw=1.8)
            ax_p.set_ylim(0, ymax)
            ax_p.set_ylabel("Imputed", fontsize=FS_LABEL - 3, fontweight="bold")
            if i < n - 1:
                ax_p.tick_params(labelbottom=False)
            else:
                ax_p.set_xlabel("Position in window (bp)", fontweight="bold")

    handles = [Patch(color=TARGET_COLOR, alpha=0.45, label=f"ENCODE ({cell})"),
               Line2D([], [], color=MODEL_COLOR, lw=2.8, label="SMIF: average over fibers"),
               Line2D([], [], color=MODEL_COLOR, lw=1.8, label="SMIF: this fiber"),
               Line2D([], [], color="black", ls="--", lw=1.4, label=f"ENCODE ({cell}) on each fiber"),
               Patch(color=BIN_COLOR, alpha=0.4, label="Central 1 kb (picked on)")]
    handles += [Patch(color=c, alpha=0.7, label=l) for l, c in FEATURES]
    fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1 - 1.55 / H))
    fig.savefig(os.path.join(OUT, f"{s['category']}_{s['gene']}_{cell}.png"), dpi=DPI, bbox_inches="tight")
    fig.savefig(os.path.join(OUT, f"{s['category']}_{s['gene']}_{cell}.pdf"), bbox_inches="tight")
    plt.close(fig)
    return True


def main():
    os.makedirs(OUT, exist_ok=True)
    sel = pd.read_csv(SEL, sep="\t")
    for sample in CELLS:
        arrays, assays = load(sample)
        for s in sel.to_dict("records"):
            if s["name"] in arrays:
                done = figure(arrays[s["name"]], assays, sample, s)
                print(f"{CELLS[sample]} {s['category']} {s['gene']}: {'ok' if done else 'no fibers'}", flush=True)


if __name__ == "__main__":
    main()
