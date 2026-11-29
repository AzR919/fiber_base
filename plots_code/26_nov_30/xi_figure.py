"""Figure: X inactivation, one gene with two copies in the same cell. At a silenced X-linked CGI promoter the inactive
copy (Xi) is CpG-methylated and closed, the active copy (Xa) is not; R1a-S should give the active mark H3K4me3 to the
active copy's fibers only. Unseen female lines HG008_3E4, GM25455 (LCL), HEK293T, with no ENCODE tracks: the test
needs only fibers and predictions (reports/Nov_30.md section 3). Separate from the sealed test: it only reuses its
trained R1a-S models and XI molecule runs after scoring.

Per-fiber predictions from the existing XI molecule runs (results/*_molecules_SEALED_R1A*_tss_chrX_chr21/), averaged
over the 3 seeds per fiber (matched by target and read). Which haplotype is the Xi: the block rule of
26_dec_04/xi_blocks.py (per HiPhase block, from the other silenced promoters' CpG methylation, the tested gene left
out), on the fibers of each promoter's majority block, as the sealed test did. Genes: silenced CGI promoters with an
Xi call and >= 5 fibers on each copy.

One row, the three cells pooled (the Xi is still called per cell and block). Panels:
  a  every fiber at every silenced CGI promoter: predicted H3K4me3 on the active vs the inactive copy
  b  per gene (gene x cell), mean over Xa fibers - mean over Xi fibers, with the median and the Wilcoxon signed-rank p
The per-cell numbers are in xi_molecules_genes.tsv.

    python plots_code/26_nov_30/xi_figure.py
Writes plots/26_nov_30/xi_molecules.{png,pdf}, xi_molecules_genes.tsv, and plots/26_nov_30/loci/loci_xi.bed +
selection_xi.tsv: per cell the N_LOCI genes with the most fibers on the less-covered copy (fiber counts only, never
predictions), for the single-locus figures (xi_loci.py).
"""
import glob
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "26_nov_13"))
sys.path.insert(0, os.path.join(HERE, "..", "26_dec_04"))
import xi_blocks as xb  # noqa: E402
from sm_stats import wilcoxon_p  # noqa: E402

OUT = "plots/26_nov_30"
TSS_BED = "/home/azr/projects/def-maxwl/azr/data/DATA_FIBER/regions/targets/tss_chrX_chr21.bed"
RUNS = {919: "SEALED_R1A_data38", 2: "SEALED_R1A_seed2_data38", 3: "SEALED_R1A_seed3_data38"}
CELLS = [("HG008_3E4", "HG008_3E4"), ("GM25455_LCL", "GM25455 (LCL)"), ("HEK293T_200U", "HEK293T")]
MARK = "h3k4me3"
COL = {"Xa": "#2a78d6", "Xi": "#eb6834"}
N_LOCI = 2


def run_dir(prefix):
    return sorted(glob.glob(f"results/*_molecules_{prefix}_mix_bal_HCT116_MCF_7_200U_*_tss_chrX_chr21"))[-1]


def fibers(sample):
    """Silenced-CGI fibers on each promoter's majority block, with copy (Xa / Xi) and the seed-mean prediction."""
    per, base = [], None
    for seed, prefix in RUNS.items():
        df = pd.read_csv(os.path.join(run_dir(prefix), f"fibers_{sample}.tsv.gz"), sep="\t")
        df = df[df.hp.isin([1, 2]) & df.ps.notna()].copy()
        if base is None:
            base = df
        per.append(df.set_index(["target", "read"])[f"pred_{MARK}"].rename(seed))
    df = base.copy()
    df["hp"] = df.hp.astype(int)
    df["ps"] = df.chrom.astype(str) + ":" + df.ps.astype(str)
    maj = df.groupby("target").ps.agg(lambda v: v.value_counts().idxmax())
    df = df[df.ps == df.target.map(maj)]
    df["meth"] = np.where(df.cpg_n_t >= xb.MIN_CPG, df.cpg_meth_t, np.nan)
    cols = [f"pred_{a}" for a in xb.MARKS] + ["cpg_meth_t", "msp_t"]
    tab = df.groupby(["target", "hp"]).agg(n=("read", "size"), n_meth=("meth", "count"), meth=("meth", "mean"),
                                           **{c: (c, "mean") for c in cols}).reset_index()
    meta = df.groupby("target").agg(chrom=("chrom", "first"), gene=("gene", "first"), cls=("class", "first"),
                                    cgi=("cgi", "first"))
    xi, _ = xb.xi_blocks(tab, meta, maj.reindex(meta.index), {})
    keep = xb.deltas(tab, xi).index                                   # Xi call and >= MIN_FIBERS on each copy
    keep = [t for t in keep if xb.group_of(meta).get(t) == "silenced_cgi"]
    df = df[df.target.isin(keep)].copy()
    df["copy"] = np.where(df.hp == df.target.map(xi), "Xi", "Xa")
    pred = pd.concat(per, axis=1).dropna().mean(1).rename("pred")
    df = df.set_index(["target", "read"]).join(pred, how="inner").reset_index()
    return df, xi, maj


def main():
    os.makedirs(os.path.join(OUT, "loci"), exist_ok=True)
    rows, picks, allf, alld = [], [], [], []
    for sample, label in CELLS:
        f, xi, maj = fibers(sample)
        g = f.groupby(["target", "copy"]).pred.agg(["mean", "size"]).unstack("copy")
        d = (g[("mean", "Xa")] - g[("mean", "Xi")]).rename("d")
        nmin = g[("size", "Xa")].combine(g[("size", "Xi")], min)
        rows.append({"cell": label, "genes": len(d), "fibers": len(f), "median_xa_minus_xi": float(d.median()),
                     "wilcoxon_p": wilcoxon_p(d), "frac_positive": float((d > 0).mean())})
        for t in nmin.sort_values(ascending=False).index[:N_LOCI]:
            picks.append({"name": t, "gene": f[f.target == t].gene.iloc[0], "cell": sample, "xi_hp": int(xi[t]),
                          "block": maj[t], "n_xa": int(g.loc[t, ("size", "Xa")]), "n_xi": int(g.loc[t, ("size", "Xi")])})
        allf.append(f.assign(cell=label))
        alld.append(d)
    f, d = pd.concat(allf, ignore_index=True), pd.concat(alld, ignore_index=True)
    med, p = float(d.median()), wilcoxon_p(d)
    rows.append({"cell": "all three", "genes": len(d), "fibers": len(f), "median_xa_minus_xi": med, "wilcoxon_p": p,
                 "frac_positive": float((d > 0).mean())})

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2), gridspec_kw={"width_ratios": [0.9, 1.1]})
    # a: every fiber, the two copies
    ax = axes[0]
    data = [f[f["copy"] == c].pred.values for c in ["Xa", "Xi"]]
    parts = ax.violinplot(data, positions=[0, 1], showextrema=False, widths=0.8)
    for b, c in zip(parts["bodies"], ["Xa", "Xi"]):
        b.set_facecolor(COL[c]); b.set_alpha(0.55)
    ax.boxplot(data, positions=[0, 1], widths=0.15, showfliers=False, medianprops={"color": "k"})
    ax.set_xticks([0, 1], [f"active X copy\n({len(data[0]):,} fibers)", f"inactive X copy\n({len(data[1]):,} fibers)"],
                  fontsize=9)
    ax.set_ylabel("predicted H3K4me3 per fiber (promoter)")
    ax.set_title(f"every fiber at {len(d)} silenced X promoters (3 cells)", fontsize=10)
    # b: per gene
    ax = axes[1]
    ax.hist(d, bins=40, color=COL["Xa"], alpha=0.7)
    ax.axvline(0, color="k", lw=0.8)
    ax.axvline(med, color="k", ls="--", lw=1)
    ax.set_title("per gene: active copy - inactive copy", fontsize=10)
    ax.text(0.03, 0.95, f"median {med:+.2f}\n{(d > 0).mean():.0%} of genes > 0\nWilcoxon p = {p:.0e}",
            transform=ax.transAxes, ha="left", va="top", fontsize=9)
    ax.set_xlabel("mean predicted H3K4me3, active-copy fibers - inactive-copy fibers", fontsize=9)
    ax.set_ylabel("genes")
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
    fig.suptitle("X inactivation: one gene, two copies in the same cell. R1a-S (trained on the HCT116 + MCF-7 mixture "
                 "only)\non unseen female lines HG008_3E4, GM25455, HEK293T (pooled), mean of 3 seeds", fontsize=10)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"xi_molecules.{ext}"), dpi=300)
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(OUT, "xi_molecules_genes.tsv"), sep="\t", index=False, float_format="%.4g")
    print(t.to_string(index=False), flush=True)

    sel = pd.DataFrame(picks)
    sel.to_csv(os.path.join(OUT, "loci", "selection_xi.tsv"), sep="\t", index=False)
    header = open(TSS_BED).readline().lstrip("#").rstrip("\n").split("\t")
    bed = pd.read_csv(TSS_BED, sep="\t", comment="#", header=None, names=header)
    out = bed[bed.name.isin(sel.name)]
    with open(os.path.join(OUT, "loci", "loci_xi.bed"), "w") as fh:
        fh.write("#" + "\t".join(out.columns) + "\n")
        out.to_csv(fh, sep="\t", header=False, index=False)
    print(sel.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
