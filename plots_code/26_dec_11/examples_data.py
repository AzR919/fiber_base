"""Dec 11 slides, example section: pull the per-read arrays of every model at the example loci into small files.

Runs on nibi after molecules_examples.sh. For each model, the newest results/*_molecules_<run>_examples_loci/ dir:
per locus and cell, the fibers with a scored span (the same fibers for every model: the input is the same), their
inputs (m6A, CpG, MSP, nucleosome, FIRE), span mask and per-bp predictions of all 8 assays. Also each cell's ENCODE
fold-change track per assay over each window (needs pyBigWig and the bigWigs, so nibi only).

    python plots_code/26_dec_11/examples_data.py
    -> plots/26_dec_11/data/examples_<model>.npz, examples_bulk.npz
"""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, ".")
CELLS = ["HCT116_200U", "MCF_7_200U"]
KEEP = ["atac", "h3k4me3", "h3k27ac", "h3k4me1", "h3k36me3", "h3k27me3", "h3k9me3", "ctcf"]
OUT = "plots/26_dec_11/data"
RUNS = {"R1a-S": "SEALED_R1A_data38_mix_bal_HCT116_MCF_7_200U_model16_uct_mid_8A_no_fire_msp_train04",
        "Pair-S": "SEALED_PAIR_data39_HCT116_MCF_7_200U_model16_uct_mid_8A_no_fire_msp_train04",
        "DEV4NF": "ABL_V1_data24_dev_loo_Panc1_200U_model16_uct_mid_8A_no_fire_msp_train04",
        "MLP-S": "SEALED_MLP_data38_mix_bal_HCT116_MCF_7_200U_model22_mlp_handcrafted_train04",
        "Rules-S": "SEALED_RULES_data38_mix_bal_HCT116_MCF_7_200U_model24_rules_train05"}
BED = "plots_code/26_dec_11/examples_loci.bed"


def targets():
    return [l.split("\t")[3] for l in open(BED) if l.strip() and not l.startswith("#")]


def main():
    os.makedirs(OUT, exist_ok=True)
    names = targets()
    windows = {}
    for key, run in RUNS.items():
        d = sorted(glob.glob(f"results/*_molecules_{run}_examples_loci"))[-1]
        assays = list(json.load(open(os.path.join(d, "run.json")))["assays"])
        out = {"assays": np.array(KEEP), "targets": np.array(names), "source": np.array(d)}
        for c in CELLS:
            z = np.load(os.path.join(d, f"arrays_{c}.npz"), allow_pickle=True)
            for t in names:
                if f"{t}::mask" not in z.files:
                    print(f"{key} {c} {t}: no arrays", flush=True)
                    continue
                mask = z[f"{t}::mask"].astype(bool)
                keep = mask.any(1)
                win = z[f"{t}::window"]
                ws = int(win[1])
                windows[t] = (str(win[0]), ws, int(win[2]) if win[2] is not None else ws + mask.shape[1])
                out[f"{c}::{t}::window"] = np.array(windows[t][1:])
                out[f"{c}::{t}::mask"] = mask[keep]
                out[f"{c}::{t}::inputs"] = z[f"{t}::inputs"][keep][:, :5].astype(np.int8)
                pred = z[f"{t}::pred"][keep].astype(np.float32)
                out[f"{c}::{t}::pred"] = np.stack([pred[:, assays.index(k), :] for k in KEEP], 1).astype(np.float16)
                if key == "R1a-S":
                    print(f"{c} {t}: {keep.sum()} fibers, window {windows[t]}", flush=True)
        np.savez_compressed(os.path.join(OUT, f"examples_{key}.npz"), **out)
        print(f"wrote {OUT}/examples_{key}.npz from {d}", flush=True)

    import pyBigWig
    from utils import load_cell_assays, load_metapaths
    m = load_metapaths("configs/metapaths.yaml")
    out = {}
    for c in CELLS:
        paths = load_cell_assays(m["cell_types"][c])
        bws = {k: pyBigWig.open(p) for k, p in paths.items()}
        for t, (chrom, ws, we) in windows.items():
            for k in KEEP:
                v = bws[k].values(chrom, ws, we, numpy=True) if k in bws else np.full(we - ws, np.nan)
                out[f"{c}::{t}::{k}"] = np.nan_to_num(np.asarray(v, dtype=np.float32))
    for t, (chrom, ws, we) in windows.items():
        out[f"{t}::window"] = np.array([ws, we])
    np.savez_compressed(os.path.join(OUT, "examples_bulk.npz"), **out)
    print(f"wrote {OUT}/examples_bulk.npz", flush=True)


if __name__ == "__main__":
    main()
