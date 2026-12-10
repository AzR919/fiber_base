"""Dec 11 slides: between-cell readouts on the sealed test (chr19, HCT116 + MCF-7), one figure for a slide.

Three panels, one per readout: fiber-origin AUC and sign accuracy at the differential bins, and the differential r at
every base, mean over the eight assays. Bars start at the value H0 would give (0.5, 0.5, 0), so their length is the
departure from H0. Bars: mean over seeds; dots: each seed. Below the models, SMIF-mix's two controls: two random halves
of one library (AUC only) and reads shuffled between windows.

Data: plots/sealed/evals/evals_table.tsv (tests t3, split_*, shuffle).

    python plots_code/26_dec_11/mol_between.py  ->  plots/26_dec_11/mol_between.{png,pdf}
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

DATA = "plots/sealed/evals/evals_table.tsv"
OUT = "plots/26_dec_11"
MODELS = ["R1a-S", "Pair-S", "R1a+F-S", "DEV4NF", "MLP-S", "Rules-S"]
CONTROLS = [("split", "Control: split library"), ("shuffle", "Control: shuffled reads")]
READOUTS = [("auc", "Fiber-origin AUC", 0.5, (0.47, 0.62)),
            ("sign", "Sign accuracy", 0.5, (0.47, 0.75)),
            ("diff_r", "Differential r", 0.0, (-0.02, 0.30))]

matplotlib.rcParams.update({"font.size": 13, "axes.labelsize": 13, "xtick.labelsize": 11, "ytick.labelsize": 13,
                            "legend.fontsize": 12, "axes.linewidth": 1.0, "xtick.major.width": 1.0,
                            "ytick.major.width": 1.0, "xtick.major.size": 4, "ytick.major.size": 4})


def row(t, test, readout, model):
    r = t[(t.test == test) & (t.readout == readout) & (t.model == model)]
    if r.empty:
        return None
    r = r.iloc[0]
    return r["mean"], [float(s) for s in str(r["seeds"]).split()]


def main():
    t = pd.read_csv(DATA, sep="\t")
    t = t[t.assay == "mean"]
    labels = [style.MODEL_NAME[m] for m in MODELS] + [c[1] for c in CONTROLS]
    ys = list(range(len(MODELS))) + [len(MODELS) + 0.6 + k for k in range(len(CONTROLS))]
    fig, axes = plt.subplots(1, 3, figsize=(10, 4.6), sharey=True, gridspec_kw={"wspace": 0.12})
    for ax, (ro, name, h0, xlim) in zip(axes, READOUTS):
        for y, m in zip(ys, MODELS):
            v = row(t, "t3", ro, m)
            col = "#5e5e5e" if m == "R1a+F-S" else style.MODEL_COL[m]
            ax.barh(y, v[0] - h0, left=h0, height=0.62, color=col, alpha=0.85, zorder=2)
            if len(v[1]) > 1:
                ax.scatter(v[1], [y] * len(v[1]), s=13, color="white", edgecolor="#333333", lw=0.8, zorder=3)
            ax.text(max([v[0]] + v[1]) + 0.004, y, f"{v[0]:.3f}"[1:] if v[0] < 1 else f"{v[0]:.2f}", va="center",
                    ha="left", fontsize=10.5, color="#333333")
        for y, (c, _) in zip(ys[len(MODELS):], CONTROLS):
            if c == "split":
                vals = [row(t, f"split_{cell}", ro, "R1a-S") for cell in ("HCT116_200U", "MCF_7_200U")]
                v = None if vals[0] is None else (np.mean([x[0] for x in vals]), sum([x[1] for x in vals], []))
            else:
                v = row(t, "shuffle", ro, "R1a-S")
            if v is None:
                ax.text(h0 + 0.004, y, "–", va="center", ha="left", fontsize=10.5, color="#999999")
                continue
            ax.barh(y, v[0] - h0, left=h0, height=0.62, color="#bbbbbb", zorder=2)
            ax.text(max(v[0], h0) + 0.004, y, f"{v[0]:.3f}", va="center", ha="left", fontsize=10.5,
                    color="#666666")
        ax.axvline(h0, color="#333333", lw=1.0, zorder=1)
        ax.text(h0, -0.75, "H0", ha="center", va="bottom", fontsize=11, color="#333333")
        ax.set_xlim(*xlim)
        ax.set_title(name, fontsize=13, pad=16)
        ax.xaxis.grid(True, color="#ececec", lw=0.8, zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels(labels)
    for lab in axes[0].get_yticklabels()[len(MODELS):]:
        lab.set_color("#666666")
        lab.set_fontsize(11)
    axes[0].get_yticklabels()[0].set_fontweight("bold")
    axes[0].set_ylim(ys[-1] + 0.6, -0.8)
    fig.text(0.99, 0.01, "bars from the H0 value; mean over seeds (dots: each seed); controls are SMIF-mix's",
             ha="right", va="bottom", fontsize=10, color="#666666")
    fig.subplots_adjust(left=0.2, right=0.985, top=0.86, bottom=0.14)
    os.makedirs(OUT, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"mol_between.{ext}"), dpi=300)
    print("wrote", os.path.join(OUT, "mol_between.png"))


if __name__ == "__main__":
    main()
