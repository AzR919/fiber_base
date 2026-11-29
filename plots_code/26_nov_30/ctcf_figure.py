"""Figure: R1a-S's predicted CTCF differs between molecules at the same CTCF sites, the way the fibers say it should
(chr19, HCT116 and MCF-7 fibers; reports/Nov_30.md section 1). Separate from the sealed test: it only reuses its
trained R1a-S models and molecule runs after scoring.

Per-fiber predictions from the sealed molecule runs (results/*_molecules_SEALED_R1A*_ctcf_sites_chr19/), averaged
over the 3 seeds per fiber (same fibers in every run, matched by target and read). Fiber states at the motif as in
26_nov_13/ctcf_footprints.py (footprint = accessible with the motif protected, open = accessible and unprotected,
nucleosome = nucleosome-covered). Sites: bound in that cell (ENCODE CTCF peak), minus the holes (no short-read data);
the same site filter as the sealed test used.

Rows: HCT116, MCF-7. Columns:
  a  one bound site: each fiber's mean predicted CTCF over the motif, by state; dashed line = the mean over all its
     fibers (what one value per site, "bulk on every molecule", would give). The site is picked by rule, not by eye:
     among sites with >= 15 footprint and >= 15 open fibers, the one whose footprint - open difference is closest to
     the median over all scored sites
  b  every bound site pooled: per-fiber predicted CTCF by state
  c  per site, mean(footprint) - mean(open) (sites with >= 3 fibers in each), with the median and
     the Wilcoxon signed-rank p

    python plots_code/26_nov_30/ctcf_figure.py
Writes plots/26_nov_30/ctcf_molecules.{png,pdf} and ctcf_molecules_sites.tsv.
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
from ctcf_footprints import fiber_state, MIN_PER_CLASS  # noqa: E402
from sm_stats import wilcoxon_p  # noqa: E402  (no scipy in the venv)

OUT = "plots/26_nov_30"
HOLES = "plots/sealed/ctcf/holes.txt"
RUNS = {919: "SEALED_R1A_data38", 2: "SEALED_R1A_seed2_data38", 3: "SEALED_R1A_seed3_data38"}
CELLS = [("HCT116_200U", "HCT116", "HCT116"), ("MCF_7_200U", "MCF-7", "MCF-7")]   # file tag, peak column, label
STATES = ["footprint", "open", "nucleosome"]
COL = {"footprint": "#eb6834", "open": "#2a78d6", "nucleosome": "#8c8c8c"}
EX_MIN = 15
COLS = ["target", "set", "read", "pred_ctcf", "m6a_rate_t", "m6a_n_t", "msp_t", "nuc_t", "m6a_rate_l", "m6a_rate_r"]


def run_dir(prefix):
    d = sorted(glob.glob(f"results/*_molecules_{prefix}_mix_bal_HCT116_MCF_7_200U_*_ctcf_sites_chr19"))
    if not d:
        raise FileNotFoundError(prefix)
    return d[-1]


def load(tag, peak, exclude):
    """Fibers at the cell's bound sites, pred_ctcf averaged over seeds, with the fiber state."""
    per = []
    for seed, prefix in RUNS.items():
        df = pd.read_csv(os.path.join(run_dir(prefix), f"fibers_{tag}.tsv.gz"), sep="\t",
                         usecols=COLS + [peak])
        df = df[~df.target.isin(exclude) & (df["set"] != "unbound") & (df[peak] > 0)]
        if not per:
            base = df.drop(columns=["pred_ctcf"]).copy()
            base["state"] = fiber_state(base)
        per.append(df.set_index(["target", "read"]).pred_ctcf.rename(seed))
    pred = pd.concat(per, axis=1).dropna()          # fibers scored in every seed
    out = base.set_index(["target", "read"]).join(pred.mean(1).rename("pred"), how="inner").reset_index()
    return out[out.state.isin(STATES)]


def per_site(f):
    g = f.groupby(["target", "state"]).pred.agg(["mean", "size"]).unstack("state")
    ok = (g[("size", "footprint")] >= MIN_PER_CLASS) & (g[("size", "open")] >= MIN_PER_CLASS)
    g = g[ok]
    return pd.DataFrame({"d": g[("mean", "footprint")] - g[("mean", "open")],
                         "n_fp": g[("size", "footprint")], "n_open": g[("size", "open")]})


def main():
    os.makedirs(OUT, exist_ok=True)
    exclude = set(open(HOLES).read().split())
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 7.2), gridspec_kw={"width_ratios": [1.0, 1.15, 1.1]})
    rng = np.random.default_rng(0)
    rows = []
    for r, (tag, peak, label) in enumerate(CELLS):
        f = load(tag, peak, exclude)
        s = per_site(f)
        med = float(s.d.median())
        p = wilcoxon_p(s.d)
        cand = s[(s.n_fp >= EX_MIN) & (s.n_open >= EX_MIN)]
        ex = (cand.d - med).abs().idxmin()
        rows.append({"cell": label, "example_site": ex, "example_d": cand.loc[ex, "d"], "sites": len(s),
                     "median_d": med, "wilcoxon_p": p, "fibers": len(f)})

        # a: one site
        ax = axes[r, 0]
        fx = f[f.target == ex]
        for i, st in enumerate(STATES):
            v = fx[fx.state == st].pred.values
            ax.scatter(i + rng.uniform(-0.22, 0.22, len(v)), v, s=9, color=COL[st], alpha=0.75, lw=0)
            if len(v):
                ax.plot([i - 0.3, i + 0.3], [v.mean()] * 2, color="k", lw=1.6)
        ax.axhline(fx.pred.mean(), color="k", ls="--", lw=0.9)
        ax.text(2.45, fx.pred.mean(), "mean of all\nfibers", va="center", fontsize=7)
        ax.set_xticks(range(3), [f"{st}\n(n={int((fx.state == st).sum())})" for st in STATES], fontsize=8)
        ax.set_xlim(-0.5, 3.1)
        ax.set_ylabel(f"{label}\npredicted CTCF per fiber (motif mean)")
        ax.set_title(f"one bound site ({ex})", fontsize=9)

        # b: all bound sites
        ax = axes[r, 1]
        data = [f[f.state == st].pred.values for st in STATES]
        parts = ax.violinplot(data, positions=range(3), showextrema=False, widths=0.8)
        for b, st in zip(parts["bodies"], STATES):
            b.set_facecolor(COL[st]); b.set_alpha(0.55)
        ax.boxplot(data, positions=range(3), widths=0.15, showfliers=False, medianprops={"color": "k"})
        ax.set_xticks(range(3), [f"{st}\n(n={len(d):,})" for st, d in zip(STATES, data)], fontsize=8)
        ax.set_title(f"all {f.target.nunique()} bound sites, every fiber", fontsize=9)

        # c: per-site difference
        ax = axes[r, 2]
        ax.hist(s.d, bins=40, color=COL["footprint"], alpha=0.7)
        ax.axvline(0, color="k", lw=0.8)
        ax.axvline(med, color="k", ls="--", lw=1)
        ax.set_title(f"per site: footprint - open ({len(s)} sites)", fontsize=9)
        ax.text(0.97, 0.95, f"median {med:+.2f}\nWilcoxon p = {p:.0e}", transform=ax.transAxes, ha="right",
                va="top", fontsize=8)
        ax.set_xlabel("mean pred CTCF, footprint fibers - open fibers")
        ax.set_ylabel("sites")
        for a in axes[r]:
            a.spines[["top", "right"]].set_visible(False)

    fig.suptitle("R1a-S (trained on the HCT116 + MCF-7 mixture only): predicted CTCF per molecule at chr19 CTCF "
                 "sites, mean of 3 seeds", fontsize=10)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"ctcf_molecules.{ext}"), dpi=200)
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(OUT, "ctcf_molecules_sites.tsv"), sep="\t", index=False, float_format="%.4g")
    print(t.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
