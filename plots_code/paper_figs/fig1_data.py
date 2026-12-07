"""Figure 1 data: the example loci, extracted into small files next to the figures so the figure can be rebuilt
without results/ or the cluster. One locus per version of the figure:

  single  NR2F6 promoter, active in HCT116 only (plots/26_nov_30/bulk/selection_bulk.tsv); arrays of
          plots_code/26_nov_30/molecules_bulk.sh
  mix     a window near CCNP where both cells carry H3K4me3, in different places (fig1_locus_select.py, the top
          H3K4me3 pick); arrays of plots_code/paper_figs/molecules_fig1.sh

SMIF-mix = R1a-S seed 919, trained on the HCT116 + MCF-7 mixture only. Each cell has a *region*: the part of the
window its fibers are ranked on (the figure picks example fibers by that ranking).

  local  (default): per-fiber predictions (all 8 assays), inputs and spans, both cells
         -> reports/figures/paper_figs/data/fig1_locus_<version>.npz
  bulk   (on nibi, needs the ENCODE bigWigs): each cell's ENCODE fold-change track for every assay over the window
         -> reports/figures/paper_figs/data/fig1_bulk_<version>.npz

    python plots_code/paper_figs/fig1_data.py [local|bulk] [single|mix|all]
"""
import glob
import json
import os
import sys

import numpy as np

CELLS = ["HCT116_200U", "MCF_7_200U"]
KEEP = ["atac", "h3k4me3", "h3k27ac", "h3k4me1", "h3k36me3", "h3k27me3", "h3k9me3", "ctcf"]
OUT = "reports/figures/paper_figs/data"
ARR = "results/*_molecules_SEALED_R1A_data38_mix_bal_HCT116_MCF_7_200U_*_{}"
LOCI = {
    "single": {"key": "bulk_active_HCT116_17235", "arrays": "loci_bulk", "gene": "NR2F6",
               "regions": {"HCT116_200U": (2000, 3000), "MCF_7_200U": (2000, 3000)}},
    # regions: each cell's specific-bin centre from plots/paper_figs/fig1_candidates_h3k4me3.tsv (1375, 3450) +- 500
    "mix": {"key": "fig1mix_h3k4me3_0_CCNP", "arrays": "fig1_loci_pick", "gene": "CCNP",
            "regions": {"HCT116_200U": (875, 1875), "MCF_7_200U": (2950, 3950)}},
}


def local(version):
    spec = LOCI[version]
    d = sorted(glob.glob(ARR.format(spec["arrays"])))[-1]
    assays = list(json.load(open(os.path.join(d, "run.json")))["assays"])
    out = {"assays": np.array(KEEP), "cells": np.array(CELLS), "source": np.array(d), "gene": np.array(spec["gene"])}
    for c in CELLS:
        z = np.load(os.path.join(d, f"arrays_{c}.npz"), allow_pickle=True)
        get = lambda f: z[f"{spec['key']}::{f}"]
        mask = get("mask").astype(bool)
        keep = mask.any(1)                                       # fibers with a scored span in the window
        out[f"{c}::window"] = get("window")
        out[f"{c}::region"] = np.array(spec["regions"][c])
        out[f"{c}::mask"] = mask[keep]
        out[f"{c}::inputs"] = get("inputs")[keep][:, :4].astype(np.int8)     # m6A, CpG, MSP, nucleosome
        pred = get("pred")[keep].astype(np.float32)
        for k in KEEP:
            out[f"{c}::pred_{k}"] = pred[:, assays.index(k), :].astype(np.float16)
        print(f"{version} {c}: {keep.sum()} fibers, window {get('window')}", flush=True)
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(os.path.join(OUT, f"fig1_locus_{version}.npz"), **out)
    print(f"wrote {OUT}/fig1_locus_{version}.npz", flush=True)


def bulk(version):
    import pyBigWig
    sys.path.insert(0, ".")
    from utils import load_cell_assays, load_metapaths
    loc = np.load(os.path.join(OUT, f"fig1_locus_{version}.npz"), allow_pickle=True)
    m = load_metapaths("configs/metapaths.yaml")
    out = {}
    for c in CELLS:
        chrom, ws, we = loc[f"{c}::window"]
        ws, we = int(ws), int(we) if we is not None else int(ws) + 5000
        for k, path in load_cell_assays(m["cell_types"][c]).items():
            bw = pyBigWig.open(path)
            out[f"{c}::{k}"] = np.nan_to_num(np.asarray(bw.values(chrom, ws, we, numpy=True), dtype=np.float32))
        out[f"{c}::window"] = np.array([chrom, ws, we], dtype=object)
    np.savez_compressed(os.path.join(OUT, f"fig1_bulk_{version}.npz"), **out)
    print(f"wrote {OUT}/fig1_bulk_{version}.npz", flush=True)


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "local"
    which = sys.argv[2] if len(sys.argv) > 2 else "all"
    for v in (LOCI if which == "all" else [which]):
        {"local": local, "bulk": bulk}[step](v)
