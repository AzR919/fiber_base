"""Figure 1 (mixture version): find chr19 windows where HCT116 and MCF-7 are both marked, but in different places.

Uses the ENCODE bulk tracks only (never model predictions), so the choice cannot favour the model. chr19 in 100 bp
bins, asinh of the mean fold change (the training target's units). A bin is *specific* to a cell when that cell's
signal is >= HI and exceeds the other cell's by >= DIFF. Slide 5 kb windows (step 500 bp); a window qualifies when each cell has
>= MIN_BP of specific bins inside its central 4 kb and the two cells' specific regions are centred >= MIN_SEP apart.
Score = the smaller of the two cells' summed specific signal. Windows overlapping regions/exclude.bed are dropped,
picks are >= 20 kb apart, and each gets the nearest GENCODE gene.

Run on nibi (needs the ENCODE bigWigs):
    python plots_code/paper_figs/fig1_locus_select.py [assay]          (default h3k4me3)
Writes plots/paper_figs/fig1_candidates_<assay>.{tsv,png} and fig1_loci_<assay>.bed (1 kb targets at the window
centres; molecule_predict.py reads the 5 kb window around each).
"""
import gzip
import os
import sys

import numpy as np
import pandas as pd
import pyBigWig
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, ".")
from utils import load_cell_assays, load_metapaths  # noqa: E402

ASSAY = sys.argv[1] if len(sys.argv) > 1 else "h3k4me3"
CHROM, B, WIN, STEP = "chr19", 100, 5000, 500
CELLS = ["HCT116_200U", "MCF_7_200U"]
HI, DIFF, MIN_BP, MIN_SEP, N_TOP, MIN_APART = 2.0, 1.5, 400, 1200, 10, 20_000
EXCLUDE = "/home/azr/projects/def-maxwl/azr/data/DATA_FIBER/regions/exclude.bed"
GTF = "/home/azr/projects/def-maxwl/azr/data/misc/annotations/gencode.v44.basic.annotation.gtf.gz"
OUT = "plots/paper_figs"


def tracks():
    m = load_metapaths("configs/metapaths.yaml")
    out = {}
    for c in CELLS:
        bw = pyBigWig.open(load_cell_assays(m["cell_types"][c])[ASSAY])
        n = bw.chroms()[CHROM] // B
        out[c] = np.arcsinh(np.nan_to_num(np.array(bw.stats(CHROM, 0, n * B, type="mean", nBins=n), dtype=float)))
    return out


def excluded(n):
    ex = np.zeros(n, bool)
    for line in open(EXCLUDE):
        f = line.split("\t")
        if f[0] == CHROM:
            ex[int(f[1]) // B: int(f[2]) // B + 1] = True
    return ex


def genes():
    rows = []
    with gzip.open(GTF, "rt") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            f = line.split("\t")
            if f[0] != CHROM or f[2] != "gene":
                continue
            name = f[8].split('gene_name "')[1].split('"')[0] if 'gene_name "' in f[8] else "?"
            tss = int(f[3]) if f[6] == "+" else int(f[4])
            rows.append((tss, name))
    return pd.DataFrame(rows, columns=["tss", "gene"]).sort_values("tss")


def main():
    t = tracks()
    a, b = t[CELLS[0]], t[CELLS[1]]
    n = min(len(a), len(b)); a, b = a[:n], b[:n]
    ex = excluded(n)
    spec = {CELLS[0]: (a >= HI) & (a - b >= DIFF), CELLS[1]: (b >= HI) & (b - a >= DIFF)}
    w, s, edge = WIN // B, STEP // B, 500 // B
    rows = []
    for i in range(0, n - w, s):
        if ex[i:i + w].any():
            continue
        cen, score = {}, []
        ok = True
        for c, sig in ((CELLS[0], a), (CELLS[1], b)):
            m = spec[c][i + edge:i + w - edge]
            if m.sum() * B < MIN_BP:
                ok = False; break
            idx = np.where(m)[0] + edge
            cen[c] = idx.mean() * B
            score.append(sig[i + idx].sum())
        if not ok or abs(cen[CELLS[0]] - cen[CELLS[1]]) < MIN_SEP:
            continue
        rows.append({"start": i * B, "end": i * B + WIN, "score": min(score),
                     "hct116_centre": cen[CELLS[0]], "mcf7_centre": cen[CELLS[1]]})
    if not rows:
        print("no qualifying window"); return
    cand = pd.DataFrame(rows).sort_values("score", ascending=False)
    picks = []
    for r in cand.to_dict("records"):
        if all(abs(r["start"] - p["start"]) >= MIN_APART for p in picks):
            picks.append(r)
        if len(picks) == N_TOP:
            break
    g = genes()
    for p in picks:
        mid = (p["start"] + p["end"]) // 2
        j = (g.tss - mid).abs().idxmin()
        p["gene"], p["gene_dist"] = g.loc[j, "gene"], int(abs(g.loc[j, "tss"] - mid))
    sel = pd.DataFrame(picks)
    os.makedirs(OUT, exist_ok=True)
    sel.to_csv(f"{OUT}/fig1_candidates_{ASSAY}.tsv", sep="\t", index=False)
    with open(f"{OUT}/fig1_loci_{ASSAY}.bed", "w") as fh:
        for k, p in enumerate(picks):
            mid = (p["start"] + p["end"]) // 2
            fh.write(f"{CHROM}\t{mid - 500}\t{mid + 500}\tfig1mix_{ASSAY}_{k}_{p['gene']}\t0\t.\n")
    print(f"{len(cand)} qualifying windows; top {len(sel)}:")
    print(sel.round(1).to_string(index=False))

    fig, axes = plt.subplots(len(picks), 1, figsize=(7, 1.0 * len(picks)), sharex=True)
    for ax, (k, p) in zip(np.atleast_1d(axes), enumerate(picks)):
        i0 = p["start"] // B
        x = np.arange(WIN // B) * B
        for c, sig, col in ((CELLS[0], a, "#0072B2"), (CELLS[1], b, "#D55E00")):
            ax.fill_between(x, 0, sig[i0:i0 + WIN // B], color=col, alpha=0.35, lw=0)
            ax.plot(x, sig[i0:i0 + WIN // B], color=col, lw=0.8)
        ax.set_ylabel(f"#{k}", rotation=0, labelpad=12)
        ax.text(0.01, 0.9, f"{CHROM}:{p['start']:,}  {p['gene']} ({p['gene_dist']:,} bp)  score {p['score']:.0f}",
                transform=ax.transAxes, fontsize=7, va="top")
    np.atleast_1d(axes)[-1].set_xlabel("position in window (bp); HCT116 blue, MCF-7 orange; asinh FC " + ASSAY)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig1_candidates_{ASSAY}.png", dpi=130)


if __name__ == "__main__":
    main()
