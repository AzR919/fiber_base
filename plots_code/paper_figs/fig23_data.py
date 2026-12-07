"""Data for paper Figures 2 (bulk per assay) and 3 (per-molecule tests), extracted into small files next to the
figures so they rebuild without results/ or plots/. All numbers are the sealed test's (chr19, HCT116 + MCF-7; X
inactivation on HG008, GM25455, HEK293T), read from its outputs after scoring; nothing is recomputed differently.

  fig2_bulk.tsv        per model, cell type and assay: own-track r, fraction of ceiling, MSE, mixture r (mean, sd
                       and seeds), from plots/sealed/evals/evals_table.tsv
  fig3_ctcf_sites.tsv  SMIF-mix, per bound CTCF site: footprinted minus open reads' mean predicted CTCF over the motif
  fig3_ctcf_example.tsv  every read at one site per cell type (the site whose difference is closest to the median,
                       by the rule of plots_code/26_nov_30/ctcf_figure.py), with its state at the motif
  fig3_xi_fibers.tsv.gz  SMIF-mix, every read at the silenced X promoters with its copy (active / inactive) and
                       predicted H3K4me3 (plots_code/26_nov_30/xi_figure.py's selection)
  fig3_models.tsv      per model, test and sample: the median effect (seed mean) and whether the test passes, from
                       plots/sealed/{ctcf/ctcf_P6, xi/xi_tests, cpg/cpg_C}.tsv

Per-read predictions are means over SMIF-mix's three seeds.

    python plots_code/paper_figs/fig23_data.py
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "26_nov_30"))
OUT = "reports/figures/paper_figs/data"
MODELS = ["R1a-S", "Pair-S", "R1a+F-S", "DEV4NF", "MLP-S", "Rules-S"]   # internal names, paper order


def bulk():
    t = pd.read_csv("plots/sealed/evals/evals_table.tsv", sep="\t")
    t = t[t.model.isin(MODELS) & (t.test.str.startswith("own_") | (t.test == "mix"))]
    t = t[t.readout.isin(["r", "frac_ceiling", "mse"])]
    t.to_csv(os.path.join(OUT, "fig2_bulk.tsv"), sep="\t", index=False)
    print(f"fig2_bulk.tsv: {len(t)} rows", flush=True)


def ctcf():
    import ctcf_figure as cf
    exclude = set(open(cf.HOLES).read().split())
    sites, ex = [], []
    for tag, peak, label in cf.CELLS:
        f = cf.load(tag, peak, exclude)
        s = cf.per_site(f)
        med = float(s.d.median())
        cand = s[(s.n_fp >= cf.EX_MIN) & (s.n_open >= cf.EX_MIN)]
        site = (cand.d - med).abs().idxmin()
        sites.append(s.reset_index().assign(cell=tag))
        ex.append(f[f.target == site][["target", "read", "state", "pred"]].assign(cell=tag))
        print(f"ctcf {tag}: {len(s)} sites, median {med:+.3f}, example {site}, {len(f)} reads", flush=True)
    pd.concat(sites).to_csv(os.path.join(OUT, "fig3_ctcf_sites.tsv"), sep="\t", index=False, float_format="%.5g")
    pd.concat(ex).to_csv(os.path.join(OUT, "fig3_ctcf_example.tsv"), sep="\t", index=False, float_format="%.5g")


def xi():
    import xi_figure as xf
    out = []
    for sample, _ in xf.CELLS:
        f, _, _ = xf.fibers(sample)
        out.append(f[["target", "gene", "read", "copy", "pred"]].assign(cell=sample))
        print(f"xi {sample}: {f.target.nunique()} genes, {len(f)} reads", flush=True)
    pd.concat(out).to_csv(os.path.join(OUT, "fig3_xi_fibers.tsv.gz"), sep="\t", index=False, float_format="%.4g")


def models():
    rows = []
    c = pd.read_csv("plots/sealed/ctcf/ctcf_P6.tsv", sep="\t")
    for _, r in c[(c.seed == "mean") & c.model.isin(MODELS)].iterrows():
        rows.append({"model": r.model, "test": "ctcf", "sample": r["sample"], "effect": r["median"],
                     "passes": bool(r["pass"]) and (r.seeds_passing == r.seeds)})
    x = pd.read_csv("plots/sealed/xi/xi_tests.tsv", sep="\t")
    x = x[(x.seed == "mean") & (x.kind == "called") & (x.group == "silenced_cgi") & x.model.isin(MODELS)]
    for _, r in x[x.mark.isin(["h3k4me3", "h3k27me3"])].iterrows():
        rows.append({"model": r.model, "test": f"xi_{r.mark}", "sample": r["sample"], "effect": r["median"],
                     "passes": str(r["pass"]) == "True"})
    g = pd.read_csv("plots/sealed/cpg/cpg_C.tsv", sep="\t")
    g = g[(g.assay == "ctcf") & (g.sites == "bound") & (g["mode"] == "meth") & g.model.isin(MODELS)]
    for (m, s), d in g.groupby(["model", "sample"]):
        ok = bool((d["median"] < 0).all() and (pd.to_numeric(d.p, errors="coerce") < 0.01).all())
        rows.append({"model": m, "test": "cpg_ctcf", "sample": s, "effect": d["median"].mean(), "passes": ok})
    t = pd.DataFrame(rows)
    t["sample"] = t["sample"].str.replace("MCF-7_200U", "MCF_7_200U")
    t.to_csv(os.path.join(OUT, "fig3_models.tsv"), sep="\t", index=False, float_format="%.5g")
    print(t.pivot_table(index="model", columns=["test", "sample"], values="effect").round(2).to_string(), flush=True)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    bulk()
    models()
    ctcf()
    xi()
