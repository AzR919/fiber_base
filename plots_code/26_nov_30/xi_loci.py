"""Single-molecule X-inactivation locus figures: one silenced X promoter, its two copies in the same cell. Fibers of
the active copy (Xa) on top, of the inactive copy (Xi) below; left the measured input (CpG calls on MSP /
nucleosome), right R1a-S's predicted H3K4me3 (seed 919), row by row the same fiber. Unseen female lines HG008_3E4,
GM25455 (LCL), HEK293T (no ENCODE tracks). Separate from the sealed test (reports/Nov_30.md section 4): it only
reuses its trained models after scoring.

Input: molecule_predict.py --save_arrays output of molecules_loci_xi.sh (results/*_molecules_SEALED_R1A*_loci_xi/)
and the genes + Xi calls of xi_figure.py (plots/26_nov_30/loci/selection_xi.tsv: per gene the cell, the HiPhase
block and the Xi haplotype from the block rule). Only the fibers of that block are drawn (haplotype labels mean
something only within a block).

Figures (plots/26_nov_30/loci/): xi_<cell>_<gene>.{png,pdf}; bottom row: mean per copy (measured CpG methylation in
200 bp; predicted H3K4me3). Shaded = TSS +- 500 bp, the window the X-inactivation test scores.

    python plots_code/26_nov_30/xi_loci.py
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

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "26_nov_13"))
sys.path.insert(0, os.path.join(HERE, "..", "26_nov_20"))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from locus_plots import (pred_image, input_image, cpg_dots, nanmean_rows, shared_limits, style, heat,  # noqa: E402
                         CPG, XI_HALF, TSS_HALF, IN_COLORS, IN_CMAP, CPG_COL)

OUT = "plots/26_nov_30/loci"
PREFIX = "SEALED_R1A_data38"            # seed 919
MARK = "h3k4me3"
COL = {"Xa": "#2a78d6", "Xi": "#eb6834"}
CELL_NAME = {"HG008_3E4": "HG008_3E4", "GM25455_LCL": "GM25455 (LCL)", "HEK293T_200U": "HEK293T"}


def load(sample):
    d = sorted(glob.glob(f"results/*_molecules_{PREFIX}_mix_bal_HCT116_MCF_7_200U_*_loci_xi"))[-1]
    z = np.load(os.path.join(d, f"arrays_{sample}.npz"), allow_pickle=True)
    assays = list(json.load(open(os.path.join(d, "run.json")))["assays"])
    out = {}
    for k in z.files:
        name, field = k.split("::")
        out.setdefault(name, {})[field] = z[k]
    fib = pd.read_csv(os.path.join(d, f"fibers_{sample}.tsv.gz"), sep="\t", usecols=["target", "read", "hp", "ps",
                                                                                    "chrom", "t_strand"])
    return out, assays, fib


def gene_figure(arrays, assays, fib, s, tss_bed):
    name, sample, cell = s["name"], s["cell"], CELL_NAME[s["cell"]]
    a = arrays[name]
    chrom, ws, _ = a["window"]
    ws = int(ws)
    b = tss_bed.loc[name]
    tss = (int(b.start) + int(b.end)) // 2
    lo, hi = tss - XI_HALF - ws, tss + XI_HALF - ws
    f = fib[fib.target == name].drop_duplicates("read").copy()
    f["block"] = pd.to_numeric(f.ps, errors="coerce")          # numeric: the id is int or float depending on NaNs
    blk = f.set_index("read").block
    hp = f.set_index("read").hp
    reads = list(a["reads"])
    want = float(str(s["block"]).split(":")[1])
    keep = [i for i, r in enumerate(reads) if blk.get(r) == want and hp.get(r) in (1, 2, 1.0, 2.0)]
    copy = np.array(["Xi" if int(hp[reads[i]]) == int(s["xi_hp"]) else "Xa" for i in keep])
    start = np.array([np.flatnonzero(a["mask"][i])[0] for i in keep])
    order = np.lexsort((start, (copy == "Xi").astype(int)))            # Xa block, then Xi
    rows = np.array(keep)[order]
    copy = copy[order]
    n, n_xa = len(rows), int((copy == "Xa").sum())
    xs = np.arange(lo, hi) + ws - tss

    img = pred_image(a, assays, MARK, rows, lo, hi)
    vmin, vmax = shared_limits([img])
    fig, ax = plt.subplots(2, 3, figsize=(10.5, 9.5),
                           gridspec_kw={"width_ratios": [0.12, 1, 1.12], "height_ratios": [3, 1]})
    ax[0, 0].imshow(np.array([[0 if c == "Xa" else 1] for c in copy]), aspect="auto", interpolation="nearest",
                    cmap=ListedColormap([COL["Xa"], COL["Xi"]]), vmin=0, vmax=1, extent=(0, 1, n, 0))
    ax[0, 0].set_xticks([])
    ax[0, 0].set_ylabel(f"{n} {cell} fibers of one gene: {n_xa} active X, {n - n_xa} inactive X")
    ax[1, 0].axis("off")
    heat(ax[0, 1], input_image(a, rows, lo, hi, cpg=True), xs[0], xs[-1] + 1, 0, 4, IN_CMAP, interpolation="nearest")
    cpg_dots(ax[0, 1], a, rows, lo, hi, xs[0])
    ax[0, 1].set_title("measured input per fiber\n(CpG calls on MSP / nucleosome)", fontsize=10)
    im = heat(ax[0, 2], img, xs[0], xs[-1] + 1, vmin, vmax, interpolation="nearest")
    ax[0, 2].set_title("R1a-S predicted H3K4me3 per fiber\n(trained on the HCT116 + MCF-7 mixture only)",
                       fontsize=10, fontweight="bold")
    ax[0, 2].set_yticks([])
    fig.colorbar(im, ax=ax[0, 2], fraction=0.05, pad=0.02).ax.tick_params(labelsize=8)

    cg = a["inputs"][rows, CPG, lo:hi].astype(float)
    called = cg != 0
    for c in ["Xa", "Xi"]:
        k = copy == c
        m = pd.Series((cg[k] == 1).sum(0)).rolling(201, center=True, min_periods=1).sum() / \
            pd.Series(called[k].sum(0)).rolling(201, center=True, min_periods=1).sum().replace(0, np.nan)
        ax[1, 1].plot(xs, m, color=COL[c], lw=1.6)
        ax[1, 2].plot(xs, nanmean_rows(img[k]), color=COL[c], lw=1.6)
    ax[1, 1].set_ylim(0, 1); ax[1, 1].set_ylabel("CpG methylation (200 bp)")
    ax[1, 1].set_title("measured, mean per copy", fontsize=9)
    ax[1, 2].set_ylabel("predicted H3K4me3"); ax[1, 2].set_title("predicted, mean per copy", fontsize=9)
    for x in list(ax[0, 1:]) + list(ax[1, 1:]):
        x.axvspan(-TSS_HALF, TSS_HALF, color="#000000", alpha=0.04, lw=0)
        x.axvline(0, color="k", lw=0.6, ls=":")
        x.set_xlim(xs[0], xs[-1] + 1)
    for x in ax[0, 1:]:
        x.axhline(n_xa, color="k", lw=1.2)
        x.set_xticks([])
    for x in ax[1, 1:]:
        style(x); x.set_xlabel(f"bp from TSS (genomic orientation, strand {b.strand})", fontsize=9)
        x.tick_params(labelsize=8)
    handles = [Patch(color=COL["Xa"], label="active X (Xa)"), Patch(color=COL["Xi"], label="inactive X (Xi)"),
               Line2D([], [], marker="o", ls="", color=CPG_COL["methylated"], label="methylated CpG"),
               Line2D([], [], marker="o", ls="", markerfacecolor=CPG_COL["unmethylated"], markeredgecolor="#555555",
                      label="unmethylated CpG"),
               Patch(color=IN_COLORS[2], label="MSP (accessible)"), Patch(color=IN_COLORS[3], label="nucleosome")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle(f"One gene, two copies: {s['gene']} (silenced on the inactive X, CGI promoter), {chrom}:{tss:,}\n"
                 f"{cell} fibers of one phase block; shaded = TSS ± 500 bp", y=1.01, fontsize=11)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"xi_{sample}_{s['gene']}.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    t0, t1 = XI_HALF - TSS_HALF, XI_HALF + TSS_HALF          # TSS +- 500 bp within the plotted window
    v = np.nanmean(img[:, t0:t1], 1)
    return {"cell": cell, "gene": s["gene"], "n_xa": n_xa, "n_xi": n - n_xa,
            "pred_xa": float(np.nanmean(v[copy == "Xa"])), "pred_xi": float(np.nanmean(v[copy == "Xi"]))}


def main():
    sel = pd.read_csv(os.path.join(OUT, "selection_xi.tsv"), sep="\t")
    bed_path = os.path.join(OUT, "loci_xi.bed")
    header = open(bed_path).readline().lstrip("#").rstrip("\n").split("\t")
    tss_bed = pd.read_csv(bed_path, sep="\t", comment="#", header=None, names=header).set_index("name")
    rec = []
    for sample in CELL_NAME:
        arrays, assays, fib = load(sample)
        for s in sel[sel.cell == sample].to_dict("records"):
            rec.append(gene_figure(arrays, assays, fib, s, tss_bed))
    t = pd.DataFrame(rec)
    t.to_csv(os.path.join(OUT, "xi_loci_summary.tsv"), sep="\t", index=False, float_format="%.4g")
    print(t.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
