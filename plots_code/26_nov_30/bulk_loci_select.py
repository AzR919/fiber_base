"""Pick chr19 loci for the "bulk deconvolved into single molecules" figures (reports/Nov_30.md section 5), from the
HCT116 and MCF-7 ENCODE bulk tracks only (never model predictions), so the choice cannot favour a model. Separate
from the sealed test: it only reuses its cells and chromosome after scoring.

chr19 in 1 kb bins; per bin, cell and assay the asinh of the mean fold change over the bin +- 1 kb (3 kb), the
training target's units. Bins overlapping regions/exclude.bed, or with no signal in any assay of either cell, are
dropped. Categories (per category the top N_PER bins, at least 50 kb apart; A = active marks ATAC, H3K4me3, H3K27ac):
  promoter_shared      min over cells of H3K4me3 + ATAC (active in both)
  active_HCT116        mean over A of (HCT116 - MCF-7), with HCT116 H3K4me3 or H3K27ac high (cell-specific)
  active_MCF7          the same, MCF-7 over HCT116
  enhancer             min over cells of H3K4me1 + H3K27ac - 2 H3K4me3 (distal: marked by H3K4me1, not H3K4me3)
  gene_body            min over cells of H3K36me3 - H3K4me3 (transcribed body, not the promoter)
  polycomb             max over cells of H3K27me3 - mean(A) (repressed by Polycomb, not active)
  heterochromatin      min over cells of H3K9me3 - mean(A) (chr19's ZNF clusters)
Each pick gets the nearest GENCODE gene name for the title.

    python plots_code/26_nov_30/bulk_loci_select.py
Writes plots/26_nov_30/bulk/loci_bulk.bed (1 kb targets; molecule_predict.py reads the 5 kb window around each)
and selection_bulk.tsv (category, bin, bulk values per cell and assay).
"""
import gzip
import os
import sys

import numpy as np
import pandas as pd
import pyBigWig

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from utils import load_cell_assays, load_metapaths  # noqa: E402

OUT = "plots/26_nov_30/bulk"
CHROM, BIN, FLANK_BINS = "chr19", 1000, 1
CELLS = {"HCT116_200U": "HCT116", "MCF_7_200U": "MCF-7"}
ASSAYS = ["atac", "h3k4me3", "h3k27ac", "h3k4me1", "h3k36me3", "h3k27me3", "h3k9me3", "ctcf"]
ACTIVE = ["atac", "h3k4me3", "h3k27ac"]
EXCLUDE = "/home/azr/projects/def-maxwl/azr/data/DATA_FIBER/regions/exclude.bed"
GTF = "/home/azr/projects/def-maxwl/azr/data/misc/annotations/gencode.v44.basic.annotation.gtf.gz"
N_PER, MIN_SEP = 2, 50_000


def bulk_bins():
    m = load_metapaths("configs/metapaths.yaml")
    out = {}
    for cell in CELLS:
        paths = load_cell_assays(m["cell_types"][cell])
        for a in ASSAYS:
            bw = pyBigWig.open(paths[a])
            n = bw.chroms()[CHROM] // BIN
            v = np.array(bw.stats(CHROM, 0, n * BIN, type="mean", nBins=n), dtype=float)
            v = np.nan_to_num(v)
            k = np.ones(2 * FLANK_BINS + 1) / (2 * FLANK_BINS + 1)
            out[(cell, a)] = np.arcsinh(np.convolve(v, k, mode="same"))
    return pd.DataFrame(out)


def excluded(n):
    ex = np.zeros(n, bool)
    for line in open(EXCLUDE):
        f = line.split("\t")
        if f[0] != CHROM:
            continue
        ex[int(f[1]) // BIN: int(f[2]) // BIN + 1] = True
    return ex


def genes():
    rows = []
    with gzip.open(GTF, "rt") as fh:
        for line in fh:
            if not line.startswith(CHROM + "\t"):
                continue
            f = line.split("\t")
            if f[2] != "gene":
                continue
            name = f[8].split('gene_name "')[1].split('"')[0]
            rows.append((int(f[3]), int(f[4]), name))
    return pd.DataFrame(rows, columns=["start", "end", "gene"])


def pick(score, ok, taken):
    order = np.argsort(-np.where(ok, score, -np.inf))
    out = []
    for i in order:
        if not ok[i] or not np.isfinite(score[i]):
            break
        if all(abs(i - j) * BIN >= MIN_SEP for j in taken + out):
            out.append(int(i))
        if len(out) == N_PER:
            break
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    B = bulk_bins()
    n = len(B)
    H, M = "HCT116_200U", "MCF_7_200U"
    g = lambda c, a: B[(c, a)].values                                          # noqa: E731
    act = {c: np.mean([g(c, a) for a in ACTIVE], 0) for c in CELLS}
    ok = ~excluded(n) & (np.vstack([B[col].values for col in B]).max(0) > 0)
    scores = {
        "promoter_shared": np.minimum(g(H, "h3k4me3") + g(H, "atac"), g(M, "h3k4me3") + g(M, "atac")),
        "active_HCT116": np.where(np.maximum(g(H, "h3k4me3"), g(H, "h3k27ac")) > 1.5, act[H] - act[M], -np.inf),
        "active_MCF7": np.where(np.maximum(g(M, "h3k4me3"), g(M, "h3k27ac")) > 1.5, act[M] - act[H], -np.inf),
        "enhancer": np.minimum(*[g(c, "h3k4me1") + g(c, "h3k27ac") - 2 * g(c, "h3k4me3") for c in CELLS]),
        "gene_body": np.minimum(*[g(c, "h3k36me3") - g(c, "h3k4me3") for c in CELLS]),
        "polycomb": np.maximum(*[g(c, "h3k27me3") - act[c] for c in CELLS]),
        "heterochromatin": np.minimum(*[g(c, "h3k9me3") - act[c] for c in CELLS]),
    }
    G = genes()
    taken, rows = [], []
    for cat, sc in scores.items():
        for i in pick(sc, ok, taken):
            taken.append(i)
            s, e = i * BIN, (i + 1) * BIN
            mid = (s + e) // 2
            dist = np.where((G.start <= mid) & (G.end >= mid), 0, np.minimum(abs(G.start - mid), abs(G.end - mid)))
            gene = G.gene.iloc[int(np.argmin(dist))]
            r = {"name": f"bulk_{cat}_{i}", "category": cat, "chrom": CHROM, "start": s, "end": e, "gene": gene,
                 "gene_dist": int(dist.min()), "score": float(sc[i])}
            for c, lab in CELLS.items():
                for a in ASSAYS:
                    r[f"{lab}_{a}"] = round(float(B[(c, a)].values[i]), 3)
            rows.append(r)
    sel = pd.DataFrame(rows)
    sel.to_csv(os.path.join(OUT, "selection_bulk.tsv"), sep="\t", index=False)
    with open(os.path.join(OUT, "loci_bulk.bed"), "w") as fh:
        fh.write("#chrom\tstart\tend\tname\tscore\tstrand\tgene\tcategory\n")
        for r in rows:
            fh.write(f"{r['chrom']}\t{r['start']}\t{r['end']}\t{r['name']}\t0\t+\t{r['gene']}\t{r['category']}\n")
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(sel[["name", "gene", "gene_dist"] + [f"{l}_{a}" for l in CELLS.values() for a in ASSAYS]].to_string(index=False))


if __name__ == "__main__":
    main()
