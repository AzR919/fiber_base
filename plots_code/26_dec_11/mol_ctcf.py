"""Dec 11 slides: the CTCF footprint test on the sealed test (chr19, HCT116 and MCF-7), SMIF-mix, one slide figure.

Left: one bound CTCF site in HCT116 (picked by rule in the paper: the site whose effect is closest to the median).
Every read's predicted CTCF over the motif, by the read's state there; bars: means; dashed: the mean of all reads,
the one value H0 would give every read. Right: footprinted minus open reads' mean predicted CTCF at every bound site
of both cell types. Per-read predictions are means over SMIF-mix's three seeds.

Data: reports/figures/paper_figs/data/fig3_ctcf_example.tsv, fig3_ctcf_sites.tsv (paper_figs/fig23_data.py).

    python plots_code/26_dec_11/mol_ctcf.py  ->  plots/26_dec_11/mol_ctcf.{png,pdf}
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "paper_figs"))
import style  # noqa: E402

style.apply()
import matplotlib  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

D = "reports/figures/paper_figs/data"
OUT = "plots/26_dec_11"
CELLS = ["HCT116_200U", "MCF_7_200U"]
STATES = ["footprint", "open", "nucleosome"]
STATE_NAME = {"footprint": "footprinted", "open": "open", "nucleosome": "nucleosome"}
rng = np.random.default_rng(0)

matplotlib.rcParams.update({"font.size": 13, "axes.labelsize": 13, "xtick.labelsize": 12, "ytick.labelsize": 11,
                            "legend.fontsize": 12, "axes.linewidth": 1.0, "xtick.major.width": 1.0,
                            "ytick.major.width": 1.0, "xtick.major.size": 4, "ytick.major.size": 4})


def left(ax, ex):
    f = ex[ex.cell == "HCT116_200U"]
    for i, st in enumerate(STATES):
        v = f[f.state == st].pred.values
        ax.scatter(i + rng.uniform(-0.22, 0.22, len(v)), v, s=22, color=style.STATE[st], lw=0, alpha=0.85, zorder=2)
        ax.plot([i - 0.32, i + 0.32], [v.mean()] * 2, color="k", lw=2.0, zorder=3)
    m = f.pred.mean()
    ax.axhline(m, color="0.35", ls=(0, (4, 3)), lw=1.2, zorder=1)
    ax.text(2.58, m - 0.08, "H0: mean of all reads", fontsize=10.5, va="top", ha="right", color="0.3")
    ax.set_xticks(range(3))
    ax.set_xticklabels([f"{STATE_NAME[st]}\n({(f.state == st).sum()} reads)" for st in STATES])
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.55, 2.6)
    ax.set_ylim(0, None)
    ax.set_ylabel("Predicted CTCF per read")
    ax.set_title(f"One bound site in HCT116 ({f.target.iloc[0].replace('ctcf_bound_', 'site ')})", fontsize=13,
                 loc="left")


def right(ax, sites):
    bins = np.linspace(-1.2, 2.9, 34)
    ymax = 0
    for c in CELLS:
        d = sites[sites.cell == c].d.values
        h, _ = np.histogram(d, bins)
        ax.hist(d, bins, histtype="step", color=style.CELL[c], lw=1.4)
        ax.hist(d, bins, histtype="stepfilled", color=style.CELL[c], alpha=0.12, lw=0)
        ymax = max(ymax, h.max())
    for k, c in enumerate(CELLS):
        d = sites[sites.cell == c].d.values
        med = np.median(d)
        ax.plot([med, med], [0, ymax * 1.08], color=style.CELL[c], lw=1.4, ls=(0, (4, 2)))
        ax.text(0.99, 0.97 - 0.1 * k, f"{style.CELL_NAME[c]}: median {med:+.2f}, {len(d)} sites",
                transform=ax.transAxes, ha="right", va="top", fontsize=12, color=style.CELL[c])
        print(c, "median", round(med, 3), "sites", len(d), "positive", round((d > 0).mean(), 3))
    ax.axvline(0, color="0.3", lw=1.0)
    ax.text(-0.05, ymax * 1.15, "H0", ha="right", va="bottom", fontsize=11, color="0.3")
    ax.set_ylim(0, ymax * 1.45)
    ax.set_xlabel("Footprinted − open reads, per site")
    ax.set_ylabel("Bound sites")
    ax.set_title("Every bound site, both cell lines", fontsize=13, loc="left")


def main():
    ex = pd.read_csv(f"{D}/fig3_ctcf_example.tsv", sep="\t")
    sites = pd.read_csv(f"{D}/fig3_ctcf_sites.tsv", sep="\t")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), gridspec_kw={"width_ratios": [1, 1.15], "wspace": 0.3})
    left(axes[0], ex)
    right(axes[1], sites)
    fig.tight_layout()
    os.makedirs(OUT, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"mol_ctcf.{ext}"), dpi=300)
    print("wrote", os.path.join(OUT, "mol_ctcf.png"))


if __name__ == "__main__":
    main()
