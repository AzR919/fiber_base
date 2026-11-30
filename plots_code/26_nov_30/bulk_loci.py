"""Bulk assays deconvolved into single molecules (reports/Nov_30.md section 5): at one chr19 locus, every HCT116 and
MCF-7 fiber with its measured input and SMIF's (R1a-S, seed 919, trained on the HCT116 + MCF-7 mixture only)
per-bp prediction for all 8 assays; underneath, each cell's average over its fibers against that cell's ENCODE bulk
track. SMIF never saw either cell's own track, so the bottom row is the deconvolution: the mixture model's
per-molecule predictions, averaged per cell, against the cell's own bulk. Separate from the sealed test: it only
reuses its trained model, cells and chromosome after scoring.

Input: molecule_predict.py --save_arrays output of molecules_bulk.sh (results/*_molecules_SEALED_R1A_data38*_loci_bulk/)
and the loci of bulk_loci_select.py (plots/26_nov_30/bulk/selection_bulk.tsv; picked from bulk tracks only).

Figures (plots/26_nov_30/bulk/): bulk_<category>_<gene>.{png,pdf}; columns: cell bar, measured input (MSP /
nucleosome / m6A, CpG calls as dots), the 8 predicted assays (shared colour scale per assay); rows: HCT116 fibers,
then MCF-7 fibers, each sorted by start; bottom row: per cell the mean over its fibers (solid) and its ENCODE bulk
(dashed), with the Pearson r between them over the window. Table: bulk_loci_r.tsv.

    python plots_code/26_nov_30/bulk_loci.py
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
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import pyBigWig

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "26_nov_13"))
sys.path.insert(0, os.path.join(HERE, "..", "26_nov_20"))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from utils import load_cell_assays, load_metapaths  # noqa: E402
from locus_plots import (pred_image, input_image, nanmean_rows, shared_limits, style, heat, pearson,  # noqa: E402
                         MSP, CPG, IN_COLORS, IN_CMAP, CPG_COL)

OUT = "plots/26_nov_30/bulk"
CELLS = {"HCT116_200U": "HCT116", "MCF_7_200U": "MCF-7"}
CCOL = {"HCT116_200U": "#d95f02", "MCF_7_200U": "#1b9e77"}
ASSAYS = [("atac", "ATAC"), ("h3k4me3", "H3K4me3"), ("h3k27ac", "H3K27ac"), ("h3k4me1", "H3K4me1"),
          ("h3k36me3", "H3K36me3"), ("h3k27me3", "H3K27me3"), ("h3k9me3", "H3K9me3"), ("ctcf", "CTCF")]
CAT = {"promoter_shared": "active promoter in both cells", "active_HCT116": "active in HCT116 only",
       "active_MCF7": "active in MCF-7 only", "enhancer": "enhancer (H3K4me1 + H3K27ac, little H3K4me3)",
       "gene_body": "transcribed gene body (H3K36me3)", "polycomb": "Polycomb (H3K27me3)",
       "heterochromatin": "heterochromatin (H3K9me3, ZNF cluster)"}
MAX_FIBERS = 60          # per cell, drawn (the means use every fiber)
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


def locus(data, s):
    name = s["name"]
    blocks, imgs, means = [], {a: [] for a, _ in ASSAYS}, {}
    chrom = ws = None
    for sample in CELLS:
        arr, assays = data[sample]
        a = arr[name]
        chrom, ws, _ = a["window"]
        ws, L = int(ws), a["mask"].shape[1]
        start = np.array([np.flatnonzero(m)[0] if m.any() else L for m in a["mask"]])
        cover = a["mask"].sum(1)
        order = [i for i in np.argsort(start) if cover[i] > 0]
        allrows = np.array(order)
        draw = allrows if len(allrows) <= MAX_FIBERS else allrows[np.linspace(0, len(allrows) - 1, MAX_FIBERS).astype(int)]
        blocks.append((sample, a, draw, allrows))
        for ak, _ in ASSAYS:
            means[(sample, ak)] = nanmean_rows(pred_image(a, assays, ak, allrows, 0, L))
            imgs[ak].append(pred_image(a, assays, ak, draw, 0, L))
    mid = (int(s["start"]) + int(s["end"])) // 2
    xs = np.arange(L) + ws - mid
    n_draw = [len(b[2]) for b in blocks]
    n_all = [len(b[3]) for b in blocks]

    w = [0.1, 1] + [1] * len(ASSAYS)
    fig, ax = plt.subplots(2, len(w), figsize=(2.5 * len(w), 10), gridspec_kw={"width_ratios": w, "height_ratios": [3, 1.1]})
    tot = sum(n_draw)
    ax[0, 0].imshow(np.array([[0]] * n_draw[0] + [[1]] * n_draw[1]), aspect="auto", interpolation="nearest",
                    cmap=ListedColormap([CCOL[c] for c in CELLS]), vmin=0, vmax=1, extent=(0, 1, tot, 0))
    ax[0, 0].set_xticks([]); ax[0, 0].set_yticks([])
    ax[0, 0].set_ylabel(f"fibers: {n_all[0]} HCT116 (top), {n_all[1]} MCF-7 (bottom)"
                        + (f"; {MAX_FIBERS} per cell drawn" if max(n_all) > MAX_FIBERS else ""), fontsize=9)
    ax[1, 0].axis("off")
    inp = np.vstack([input_image(b[1], b[2], 0, L, cpg=True) for b in blocks])
    heat(ax[0, 1], inp, xs[0], xs[-1] + 1, 0, 4, IN_CMAP, interpolation="nearest")
    off = 0
    for b in blocks:                                  # CpG calls as dots, block by block
        x = b[1]["inputs"][b[2], CPG, :]
        mk = b[1]["mask"][b[2], :]
        for val, key in [(-1, "unmethylated"), (1, "methylated")]:
            r, c = np.nonzero((x == val) & mk)
            ax[0, 1].scatter(c + xs[0] + 0.5, r + off + 0.5, s=1.2, color=CPG_COL[key],
                             edgecolor="#555555" if val == -1 else "none", linewidths=0.15, zorder=3)
        off += len(b[2])
    ax[0, 1].set_title("measured input\n(MSP / nucleosome, m6A; CpG dots)", fontsize=9)
    for sample, a, draw, allrows in blocks:
        msp = (a["inputs"][allrows, MSP, :] == 1).astype(float)
        msp[~a["mask"][allrows]] = np.nan
        ax[1, 1].plot(xs, pd.Series(nanmean_rows(msp)).rolling(51, center=True, min_periods=5).mean(),
                      color=CCOL[sample], lw=1.4)
    ax[1, 1].set_ylabel("accessible fraction (MSP)", fontsize=8); ax[1, 1].set_title("measured, mean per cell", fontsize=8)
    rec = []
    for j, (ak, lab) in enumerate(ASSAYS):
        img = np.vstack(imgs[ak])
        vmin, vmax = shared_limits([img])
        im = heat(ax[0, j + 2], img, xs[0], xs[-1] + 1, vmin, vmax, interpolation="nearest")
        ax[0, j + 2].set_title(f"SMIF predicted {lab}", fontsize=10, fontweight="bold")
        ax[0, j + 2].set_yticks([])
        fig.colorbar(im, ax=ax[0, j + 2], fraction=0.05, pad=0.02, location="bottom").ax.tick_params(labelsize=6)
        rs = []
        for sample in CELLS:
            bk = bulk_track(sample, ak, chrom, ws, ws + L)
            ax[1, j + 2].plot(xs, means[(sample, ak)], color=CCOL[sample], lw=1.4)
            ax[1, j + 2].plot(xs, bk, color=CCOL[sample], lw=1.2, ls="--")
            r = pearson(means[(sample, ak)], bk)
            rs.append(r)
            rec.append({"locus": name, "category": s["category"], "gene": s["gene"], "cell": CELLS[sample],
                        "assay": lab, "r_mean_vs_bulk": r,
                        "pred_mean_centre": float(np.nanmean(means[(sample, ak)][L // 2 - 500: L // 2 + 500])),
                        "bulk_centre": float(bk[L // 2 - 500: L // 2 + 500].mean())})
        ax[1, j + 2].set_title(f"r with bulk: HCT116 {rs[0]:.2f}, MCF-7 {rs[1]:.2f}", fontsize=8)
    for x in list(ax[0, 1:]):
        x.axhline(n_draw[0], color="k", lw=1.2)
        x.set_xticks([])
    for x in list(ax[0, 1:]) + list(ax[1, 1:]):
        x.axvspan(-500, 500, color="#000000", alpha=0.04, lw=0)
        x.set_xlim(xs[0], xs[-1] + 1)
    for x in ax[1, 1:]:
        style(x); x.set_xlabel("bp from locus centre", fontsize=8); x.tick_params(labelsize=7)
    handles = [Patch(color=CCOL[c], label=f"{l} fibers") for c, l in CELLS.items()] + \
              [Line2D([], [], color="#555555", lw=1.4, label="mean over the cell's fibers (SMIF)"),
               Line2D([], [], color="#555555", lw=1.2, ls="--", label="the cell's ENCODE bulk"),
               Patch(color=IN_COLORS[2], label="MSP"), Patch(color=IN_COLORS[3], label="nucleosome"),
               Patch(color=IN_COLORS[4], label="m6A call"),
               Line2D([], [], marker="o", ls="", color=CPG_COL["methylated"], label="methylated CpG")]
    fig.legend(handles=handles, loc="lower center", ncol=8, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle(f"Bulk deconvolved into single molecules: {CAT[s['category']]}, {s['gene']} "
                 f"({chrom}:{mid:,}); SMIF trained on the HCT116 + MCF-7 mixture only, seed 919; "
                 f"shaded = the 1 kb the locus was picked on", y=1.0, fontsize=12)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"bulk_{s['category']}_{s['gene']}.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    return rec


def main():
    sel = pd.read_csv(os.path.join(OUT, "selection_bulk.tsv"), sep="\t")
    data = {sample: load(sample) for sample in CELLS}
    rec = []
    for s in sel.to_dict("records"):
        rec += locus(data, s)
    t = pd.DataFrame(rec)
    t.to_csv(os.path.join(OUT, "bulk_loci_r.tsv"), sep="\t", index=False, float_format="%.3g")
    with pd.option_context("display.width", 250):
        print(t.pivot_table(index=["category", "gene", "cell"], columns="assay", values="r_mean_vs_bulk",
                            sort=False).round(2).to_string(), flush=True)


if __name__ == "__main__":
    main()
