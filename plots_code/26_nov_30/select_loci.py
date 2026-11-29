"""Pick the CTCF sites for the 30 Nov single-molecule locus figures (sealed pair, chr19), as 26_nov_20/select_loci.py
did for GM12878: from measured data only (fiber states at the motif, never model predictions), so the choice cannot
favour a model. Separate from the sealed test (reports/Nov_30.md): it only reuses its models and cells after scoring.

Per cell (HCT116, MCF-7; fiber states as in 26_nov_13/ctcf_footprints.py, fibers from the seed-919 R1a-S sealed run,
which are the same in every run):
  bound      the cell has a CTCF peak; not a hole (no short-read data); the N_BOUND sites with the most fibers in the
             smaller of the footprint / open states, so both states are well populated
  unbound    a motif with no peak in either cell, not a hole; the one with the most accessible (footprint + open)
             fibers in that cell

    python plots_code/26_nov_30/select_loci.py
Writes plots/26_nov_30/loci/loci_ctcf.bed (same columns and header as ctcf_sites_chr19.bed, for molecule_predict.py
--save_arrays) and selection.tsv (site, the cell it was picked for, fiber counts).
"""
import glob
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "26_nov_13"))
from ctcf_footprints import fiber_state  # noqa: E402

TARGETS = "/home/azr/projects/def-maxwl/azr/data/DATA_FIBER/regions/targets/ctcf_sites_chr19.bed"
HOLES = "plots/sealed/ctcf/holes.txt"
OUT = "plots/26_nov_30/loci"
CELLS = [("HCT116_200U", "HCT116"), ("MCF_7_200U", "MCF-7")]   # sample, peak column in the BED / fibers file
N_BOUND, N_UNBOUND = 3, 1


def read_bed(path):
    header = open(path).readline().lstrip("#").rstrip("\n").split("\t")
    return pd.read_csv(path, sep="\t", comment="#", header=None, names=header)


def main():
    os.makedirs(OUT, exist_ok=True)
    d = sorted(glob.glob("results/*_molecules_SEALED_R1A_data38_mix_bal_HCT116_MCF_7_200U_*_ctcf_sites_chr19"))[-1]
    bed = read_bed(TARGETS)
    holes = set(open(HOLES).read().split())
    rows, names = [], []
    for sample, peak in CELLS:
        f = pd.read_csv(os.path.join(d, f"fibers_{sample}.tsv.gz"), sep="\t",
                        usecols=["target", "m6a_rate_t", "m6a_n_t", "msp_t", "nuc_t", "m6a_rate_l", "m6a_rate_r"])
        f["state"] = fiber_state(f)
        n = f.groupby(["target", "state"]).size().unstack(fill_value=0)
        b = bed[~bed.name.isin(holes)].join(n, on="name").fillna({"footprint": 0, "open": 0, "nucleosome": 0})
        bound = b[(b.set != "unbound") & (b[peak] > 0)].copy()
        bound["key"] = bound[["footprint", "open"]].min(1)
        unb = b[(b.set == "unbound")].copy()
        unb["key"] = unb.footprint + unb.open
        for grp, sel in [("bound", bound.sort_values("key", ascending=False).head(N_BOUND)),
                         ("unbound", unb.sort_values("key", ascending=False).head(N_UNBOUND))]:
            for r in sel.itertuples():
                names.append(r.name)
                rows.append({"name": r.name, "cell": sample, "group": grp, "chrom": r.chrom, "start": r.start,
                             "end": r.end, "motif_score": r.score, "n_footprint": int(r.footprint),
                             "n_open": int(r.open), "n_nucleosome": int(r.nucleosome)})
    out = bed[bed.name.isin(names)]
    with open(os.path.join(OUT, "loci_ctcf.bed"), "w") as fh:
        fh.write("#" + "\t".join(out.columns) + "\n")
        out.to_csv(fh, sep="\t", header=False, index=False)
    sel = pd.DataFrame(rows)
    sel.to_csv(os.path.join(OUT, "selection.tsv"), sep="\t", index=False)
    print(sel.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
