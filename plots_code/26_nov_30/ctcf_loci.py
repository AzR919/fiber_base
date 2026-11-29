"""Single-molecule CTCF locus figures on the sealed pair (chr19, HCT116 and MCF-7 fibers), as 26_nov_20/locus_plots.py
made for GM12878: at one CTCF site, every fiber's per-bp predicted CTCF next to its measured input, so footprinted
fibers can be compared with open ones. Model: R1a-S (trained on the HCT116 + MCF-7 mixture only), 3 seeds.
Separate from the sealed test (reports/Nov_30.md): it only reuses the sealed-test models and cells after scoring.

Input: molecule_predict.py --save_arrays output of molecules_loci.sh (results/*_molecules_SEALED_R1A*_loci_ctcf/):
arrays_<sample>.npz (per target: pred (n, K, L), inputs (n, 5, L), mask (n, L), reads, window) and
fibers_<sample>.tsv.gz (per-fiber input summaries, for the fiber states). Sites: select_loci.py (measured data only).
Each site is drawn with the fibers of the cell it was picked for, and that cell's ENCODE bulk track.

Figures (plots/26_nov_30/loci/):
  ctcf_<cell>_<site>.{png,pdf}  one locus, different fibers: fibers sorted by state at the motif (footprint / open /
                          nucleosome); two columns, the measured input and R1a-S's predicted CTCF (seed 919), row by
                          row the same fiber; bottom row: mean per state (measured m6A rate; predicted CTCF with the
                          cell's ENCODE bulk CTCF, asinh fold change, the training target's units). 300 dpi, nearest-
                          pixel drawing (no smoothing), PDF for print
  ctcf_loci_summary.{png,pdf}  per site, mean predicted CTCF over the motif per state, each of the 3 seeds
Tables: ctcf_loci_summary.tsv, ctcf_loci_shape.tsv.

    python plots_code/26_nov_30/ctcf_loci.py
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import pyBigWig

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "26_nov_13"))
sys.path.insert(0, os.path.join(HERE, "..", "26_nov_20"))
sys.path.insert(0, os.path.join(HERE, "..", ".."))   # repo root (utils)
from utils import load_cell_assays, load_metapaths  # noqa: E402
from ctcf_footprints import fiber_state  # noqa: E402
from locus_plots import (pred_image, input_image, nanmean_rows, shared_limits, style, heat, pearson,  # noqa: E402
                         M6A, CTCF_HALF, STATE_ORDER, STATE_COL, IN_COLORS, IN_CMAP, BULK_COL)

OUT = "plots/26_nov_30/loci"
SEL = os.path.join(OUT, "selection.tsv")
# (label, run prefix); seed 919 first
RUNS = [("R1a-S", "SEALED_R1A_data38"), ("R1a-S seed 2", "SEALED_R1A_seed2_data38"),
        ("R1a-S seed 3", "SEALED_R1A_seed3_data38")]
CELL_NAME = {"HCT116_200U": "HCT116", "MCF_7_200U": "MCF-7"}
_BW = {}


def bulk_track(sample, assay, chrom, start, end):
    """ENCODE bulk signal of `sample` over [start, end), asinh(fold change) as in training (NaN -> 0)."""
    if (sample, assay) not in _BW:
        m = load_metapaths("configs/metapaths.yaml")
        _BW[(sample, assay)] = pyBigWig.open(load_cell_assays(m["cell_types"][sample])[assay])
    v = np.nan_to_num(np.asarray(_BW[(sample, assay)].values(chrom, start, end, numpy=True), dtype=np.float64))
    return np.arcsinh(v)


def load_run(prefix, sample):
    d = sorted(glob.glob(f"results/*_molecules_{prefix}_mix_bal_HCT116_MCF_7_200U_*_loci_ctcf"))[-1]
    z = np.load(os.path.join(d, f"arrays_{sample}.npz"), allow_pickle=True)
    assays = list(json.load(open(os.path.join(d, "run.json")))["assays"])
    out = {}
    for k in z.files:
        name, field = k.split("::")
        out.setdefault(name, {})[field] = z[k]
    fib = pd.read_csv(os.path.join(d, f"fibers_{sample}.tsv.gz"), sep="\t")
    return out, assays, fib


def aligned(runs, name):
    """Reads present in every run at this target, in the first run's order, and per-run index arrays."""
    first = runs[RUNS[0][0]][0][name]["reads"]
    common = [r for r in dict.fromkeys(first) if all(r in set(runs[l][0][name]["reads"]) for l, _ in RUNS)]
    idx = {}
    for label, _ in RUNS:
        pos = {r: i for i, r in reversed(list(enumerate(runs[label][0][name]["reads"])))}
        idx[label] = np.array([pos[r] for r in common])
    return common, idx


def ctcf_site(runs, sample, s):
    name, cell = s["name"], CELL_NAME[sample]
    a0 = runs[RUNS[0][0]][0][name]
    chrom, ws, _ = a0["window"]
    ws = int(ws)
    mid = (int(s["start"]) + int(s["end"])) // 2
    lo, hi = mid - CTCF_HALF - ws, mid + CTCF_HALF - ws
    common, idx = aligned(runs, name)
    fib = runs[RUNS[0][0]][2]
    fib = fib[fib.target == name].drop_duplicates("read").copy()
    fib["state"] = fiber_state(fib)
    state = fib.set_index("read").state.reindex(common).fillna("other").values
    start = np.array([np.flatnonzero(a0["mask"][i])[0] for i in idx[RUNS[0][0]]])
    order = np.lexsort((start, [STATE_ORDER.index(x) for x in state]))
    state = state[order]
    rows = {l: idx[l][order] for l in idx}
    xs = np.arange(lo, hi) + ws - mid

    label0 = RUNS[0][0]
    a_pred = runs[label0][0][name]
    bulk = bulk_track(sample, "ctcf", chrom, ws + lo, ws + hi)
    img = pred_image(a_pred, runs[label0][1], "ctcf", rows[label0], lo, hi)
    vmin, vmax = shared_limits([img])
    shape = []

    # two columns (measured input, predicted CTCF) next to the state bar; per-state means underneath
    fig, ax = plt.subplots(2, 3, figsize=(10.5, 9.5),
                           gridspec_kw={"width_ratios": [0.12, 1, 1.12], "height_ratios": [3, 1]})
    n = len(state)
    ax[0, 0].imshow(np.array([[STATE_ORDER.index(x)] for x in state]), aspect="auto", interpolation="nearest",
                    cmap=ListedColormap([STATE_COL[k] for k in STATE_ORDER]), vmin=0, vmax=3, extent=(0, 1, n, 0))
    ax[0, 0].set_xticks([]); ax[0, 0].set_ylabel(f"{n} {cell} fibers at the same site, sorted by state at the motif")
    ax[1, 0].axis("off")
    heat(ax[0, 1], input_image(a0, rows[label0], lo, hi), xs[0], xs[-1] + 1, 0, 4, IN_CMAP, interpolation="nearest")
    ax[0, 1].set_title("measured input per fiber\n(m6A calls on MSP / nucleosome)", fontsize=10)
    im = heat(ax[0, 2], img, xs[0], xs[-1] + 1, vmin, vmax, interpolation="nearest")
    ax[0, 2].set_title("R1a-S predicted CTCF per fiber\n(trained on the HCT116 + MCF-7 mixture only)", fontsize=10,
                       fontweight="bold")
    ax[0, 2].set_yticks([])
    fig.colorbar(im, ax=ax[0, 2], fraction=0.05, pad=0.02).ax.tick_params(labelsize=8)

    m6 = a0["inputs"][rows[label0], M6A, lo:hi].astype(float)
    m6[m6 == 0] = np.nan
    m6 = (m6 == 1).astype(float) + np.where(np.isnan(m6), np.nan, 0)
    r = {}
    for st in ["footprint", "open", "nucleosome"]:
        k = state == st
        prof = pd.Series(nanmean_rows(m6[k])).rolling(21, center=True, min_periods=5).mean()
        ax[1, 1].plot(xs, prof, color=STATE_COL[st], lw=1.6)
        p = nanmean_rows(img[k])
        ax[1, 2].plot(xs, p, color=STATE_COL[st], lw=1.6)
        r[st] = pearson(p, bulk)
        shape.append({"site": name, "cell": cell, "group": s["group"], "run": label0, "assay": "ctcf", "state": st,
                      "r_with_bulk": r[st]})
    ax[1, 1].set_ylabel("m6A rate (21 bp)"); ax[1, 1].set_title("measured, mean per state", fontsize=9)
    ax[1, 2].plot(xs, bulk, color=BULK_COL, lw=1.6, ls="--")
    ax[1, 2].set_ylabel("predicted CTCF"); ax[1, 2].set_title("predicted, mean per state (dashed: bulk)", fontsize=9)
    for a in list(ax[0, 1:]) + list(ax[1, 1:]):
        a.axvline(-7.5, color="k", lw=0.6, ls=":"); a.axvline(7.5, color="k", lw=0.6, ls=":")
        a.set_xlim(xs[0], xs[-1] + 1)
    for a in ax[1, 1:]:
        style(a); a.set_xlabel("bp from motif centre", fontsize=9); a.tick_params(labelsize=8)
    for a in ax[0, 1:]:
        a.set_xticks([])
    counts = ", ".join(f"{(state == k).sum()} {k}" for k in STATE_ORDER if (state == k).sum())
    handles = [Patch(color=STATE_COL[k], label=k) for k in ["footprint", "open", "nucleosome"]] + \
              [Line2D([], [], color=BULK_COL, lw=1.6, ls="--", label=f"ENCODE {cell} bulk CTCF"),
               Patch(color=IN_COLORS[2], label="MSP"), Patch(color=IN_COLORS[3], label="nucleosome (input)"),
               Patch(color=IN_COLORS[4], label="m6A call")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.06))
    kind = f"bound in {cell}" if s["group"] == "bound" else "unbound motif (no peak in HCT116 or MCF-7)"
    fig.suptitle(f"One locus, different fibers: CTCF motif {chrom}:{int(s['start']):,} ({name}, {kind})\n"
                 f"{cell} fibers: {counts}; dotted lines = motif", y=1.01, fontsize=11)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"ctcf_{cell}_{name}.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    rec = []
    for label, _ in RUNS:
        p = pred_image(runs[label][0][name], runs[label][1], "ctcf", rows[label],
                       lo + CTCF_HALF - 7, lo + CTCF_HALF + 8)
        v = np.nanmean(p, 1)
        for st in ["footprint", "open", "nucleosome"]:
            rec.append({"site": name, "cell": cell, "group": s["group"], "run": label, "state": st,
                        "mean_pred_ctcf": float(np.nanmean(v[state == st])), "n": int((state == st).sum()),
                        "bulk_ctcf_motif": float(bulk[CTCF_HALF - 7:CTCF_HALF + 8].mean())})
    return rec, shape


def summary(rec):
    df = pd.DataFrame(rec)
    df.to_csv(os.path.join(OUT, "ctcf_loci_summary.tsv"), sep="\t", index=False, float_format="%.4g")
    keys = list(dict.fromkeys(zip(df.cell, df.site)))
    labels = [l for l, _ in RUNS]
    fig, ax = plt.subplots(1, len(keys), figsize=(3.2 * len(keys), 3.8), sharey=True)
    for k, (cell, site) in enumerate(keys):
        a = ax[k]
        d = df[(df.cell == cell) & (df.site == site)]
        for j, st in enumerate(["footprint", "open", "nucleosome"]):
            v = [d[(d.run == l) & (d.state == st)].mean_pred_ctcf.iloc[0] for l in labels]
            a.plot(np.arange(len(labels)) + (j - 1) * 0.12, v, "o", color=STATE_COL[st], ms=7, mec="white", mew=1)
        b = d.bulk_ctcf_motif.iloc[0]
        if b > 0:
            a.axhline(b, color=BULK_COL, lw=1.2, ls="--")
        a.set_xticks(range(len(labels))); a.set_xticklabels(["919", "2", "3"], fontsize=8)
        a.set_xlabel("R1a-S seed", fontsize=8)
        a.set_title(f"{cell}\n{site} ({d.group.iloc[0]})", fontsize=9)
        style(a)
    ax[0].set_ylabel("mean predicted CTCF over the motif")
    fig.legend(handles=[Line2D([], [], marker="o", ls="", color=STATE_COL[s], label=s)
                        for s in ["footprint", "open", "nucleosome"]] +
                       [Line2D([], [], color=BULK_COL, lw=1.2, ls="--", label="ENCODE bulk CTCF at the motif (that cell)")],
               loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"ctcf_loci_summary.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(df.pivot_table(index=["cell", "site", "state"], columns="run", values="mean_pred_ctcf", sort=False).round(2),
          flush=True)


def main():
    sel = pd.read_csv(SEL, sep="\t")
    rec, shape = [], []
    for sample in CELL_NAME:
        runs = {label: load_run(prefix, sample) for label, prefix in RUNS}
        for s in sel[sel.cell == sample].to_dict("records"):
            r, sh = ctcf_site(runs, sample, s)
            rec += r; shape += sh
    summary(rec)
    pd.DataFrame(shape).to_csv(os.path.join(OUT, "ctcf_loci_shape.tsv"), sep="\t", index=False, float_format="%.4g")


if __name__ == "__main__":
    main()
