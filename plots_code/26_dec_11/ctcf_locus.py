"""Dec 11 slides: one bound CTCF site, single reads, all-inputs vs no-FIRE model (slide version of
plots/26_nov_20/loci/ctcf_ctcf_bound_306.png, Nov_20_figs.md).

Two steps, because the per-read predictions live on the cluster:

    python plots_code/26_dec_11/ctcf_locus.py extract   (on the cluster, repo root)
        -> plots/26_dec_11/ctcf_locus_<site>.npz: fiber states, measured input, predicted CTCF of DEV4 (all inputs)
           and DEV4NF (no FIRE), seed 919, the ENCODE GM12878 bulk CTCF track; reads and their order exactly as in
           plots_code/26_nov_20/locus_plots.py
    python plots_code/26_dec_11/ctcf_locus.py plot      (locally)
        -> plots/26_dec_11/ctcf_locus.{png,pdf}
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = "plots/26_dec_11"
SITE = "ctcf_bound_306"
NPZ = os.path.join(OUT, f"ctcf_locus_{SITE}.npz")
SHOW = [("DEV4", "All inputs"), ("DEV4NF", "No FIRE")]        # seed-919 runs of locus_plots.RUNS


def extract():
    import pandas as pd
    sys.path.insert(0, os.path.join(HERE, "..", "26_nov_20"))
    import locus_plots as L

    sel = pd.read_csv(os.path.join(L.OUT, "selection.tsv"), sep="\t")
    runs = L.load_all("loci_ctcf")
    name = SITE
    a0 = runs[L.RUNS[0][0]][0][name]
    chrom, ws, _ = a0["window"]
    ws = int(ws)
    s = sel.set_index("name").loc[name]
    mid = (int(s.start) + int(s.end)) // 2
    lo, hi = mid - L.CTCF_HALF - ws, mid + L.CTCF_HALF - ws
    common, idx = L.aligned(runs, name)
    fib = runs[L.RUNS[0][0]][2]
    fib = fib[fib.target == name].drop_duplicates("read").copy()
    fib["state"] = L.fiber_state(fib)
    state = fib.set_index("read").state.reindex(common).fillna("other").values
    start = np.array([np.flatnonzero(a0["mask"][i])[0] for i in idx[L.RUNS[0][0]]])
    order = np.lexsort((start, [L.STATE_ORDER.index(x) for x in state]))
    state = state[order]
    rows = {k: idx[k][order] for k in idx}
    r0 = rows[L.RUNS[0][0]]
    x, m = a0["inputs"][r0, :, lo:hi], a0["mask"][r0, lo:hi]
    out = dict(state=state.astype(str), xs=np.arange(lo, hi) + ws - mid, mask=m,
               m6a=x[:, L.M6A].astype(np.int8), msp=x[:, L.MSP].astype(np.int8), nuc=x[:, L.NUC].astype(np.int8),
               fire=x[:, 4].astype(np.int8),
               bulk=L.bulk_track("ctcf", chrom, ws + lo, ws + hi).astype(np.float32),
               meta=np.array([chrom, int(s.start), int(s.end), s.motif_score, s.group]))
    for label, _ in SHOW:
        out[f"pred_{label}"] = L.pred_image(runs[label][0][name], runs[label][1], "ctcf", rows[label], lo, hi)
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(NPZ, **out)
    print("wrote", NPZ, {k: v.shape for k, v in out.items()}, flush=True)


def plot():
    import matplotlib
    sys.path.insert(0, os.path.join(HERE, "..", "paper_figs"))
    import style
    style.apply()
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    matplotlib.rcParams.update({"font.size": 12, "axes.labelsize": 12, "axes.titlesize": 13, "xtick.labelsize": 10.5,
                                "ytick.labelsize": 10.5, "legend.fontsize": 11.5, "axes.linewidth": 1.0,
                                "xtick.major.width": 1.0, "ytick.major.width": 1.0, "xtick.major.size": 3.5,
                                "ytick.major.size": 3.5})
    z = np.load(NPZ, allow_pickle=True)
    state, xs, mask = z["state"], z["xs"], z["mask"]
    chrom, ms, me, score, group = z["meta"]
    states = ["footprint", "open", "nucleosome", "other"]
    scol = {"footprint": style.STATE["footprint"], "open": style.STATE["open"], "nucleosome": "#9a9a9a",
            "other": "#e6e6e6"}
    n = len(state)

    # measured input: 0 outside the read, 1 linker, 2 accessible patch, 3 nucleosome, 4 m6A call
    img = np.where(mask, 1, 0)
    img[(z["msp"] == 1) & mask] = 2
    if "fire" in z.files:                                  # FIRE MSPs (a subset of MSPs; input the no-FIRE model ignores)
        img[(z["fire"] == 1) & mask] = 5
    img[(z["nuc"] == 1) & mask] = 3
    img[(z["m6a"] == 1) & mask] = 4
    # FIRE is a pale background: m6A (pink) is painted over it and has to stay legible
    in_cols = ["#ffffff", "#f2f2f2", "#8fd3bd", style.FEATURE["nuc"], style.FEATURE["m6A"], "#fdbe85"]
    preds = [z[f"pred_{k}"] for k, _ in SHOW]
    v = np.concatenate([p[np.isfinite(p)] for p in preds])
    vmin, vmax = np.percentile(v, 1), np.percentile(v, 99)

    def mean_rows(a, k):
        with np.errstate(invalid="ignore"):
            prof = np.nanmean(a[state == k], 0)
        prof[np.isfinite(a[state == k]).sum(0) < 3] = np.nan
        return prof

    fig = plt.figure(figsize=(10, 6.2))
    gs = fig.add_gridspec(2, 5, width_ratios=[0.07, 1, 1, 1, 0.04], height_ratios=[2.5, 1], wspace=0.3,
                          hspace=0.14, left=0.075, right=0.93, top=0.865, bottom=0.2)
    ext = (xs[0], xs[-1] + 1, n, 0)
    axs = fig.add_subplot(gs[0, 0])
    axs.imshow(np.array([[states.index(x)] for x in state]), aspect="auto", extent=(0, 1, n, 0),
               cmap=ListedColormap([scol[k] for k in states]), vmin=0, vmax=3, interpolation="nearest")
    axs.set_xticks([])
    axs.set_ylabel(f"{n} reads, sorted by state at the motif")
    top = [fig.add_subplot(gs[0, j]) for j in (1, 2, 3)]
    bot = [fig.add_subplot(gs[1, j]) for j in (1, 2, 3)]
    top[0].imshow(img, aspect="auto", extent=ext, cmap=ListedColormap(in_cols), vmin=0, vmax=5,
                  interpolation="antialiased")
    top[0].set_title("Measured input")
    for a, p, (_, lab) in zip(top[1:], preds, SHOW):
        im = a.imshow(p, aspect="auto", extent=ext, cmap="Blues", vmin=vmin, vmax=vmax, interpolation="nearest")
        a.set_title(f"{lab}: predicted CTCF", fontweight="bold" if lab == "No FIRE" else None)
    cax = fig.add_subplot(gs[0, 4])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("predicted CTCF (asinh FC)", fontsize=10.5)
    for a in top:
        a.set_xticks([])
        a.set_yticks([])
    axs.set_yticks([0, 40, 80, 120])

    # bottom row: measured m6A rate per state, then mean predicted CTCF per state with the bulk track
    m6 = np.where(mask, (z["m6a"] == 1).astype(float), np.nan)
    m6[(z["m6a"] == 0)] = np.nan
    import pandas as pd
    for k in ["footprint", "open", "nucleosome"]:
        prof = pd.Series(mean_rows(m6, k)).rolling(21, center=True, min_periods=5).mean()
        bot[0].plot(xs, prof, color=scol[k], lw=1.8)
    bot[0].set_ylabel("m6A rate")
    ymax = 0
    for a, p in zip(bot[1:], preds):
        for k in ["footprint", "open", "nucleosome"]:
            a.plot(xs, mean_rows(p, k), color=scol[k], lw=1.8)
        a.plot(xs, z["bulk"], color="#1a1a1a", lw=1.5, ls="--")
        ymax = max(ymax, a.get_ylim()[1])
    for a in bot[1:]:
        a.set_ylim(0, ymax)
    for a in bot:
        a.set_title("mean per read state", fontsize=11)
    for a in top + bot:
        for xv in (-7.5, 7.5):
            a.axvline(xv, color="#555555", lw=0.7, ls=":")
        a.set_xlim(xs[0], xs[-1] + 1)
    for a in bot:
        a.grid(axis="y", color="#ececec", lw=0.8)
        a.set_axisbelow(True)
        a.set_xticks([-200, 0, 200])
        a.set_xlabel("bp from motif centre")

    counts = {k: int((state == k).sum()) for k in states}
    fig.suptitle(f"One bound CTCF site in GM12878: {chrom}:{int(ms):,}–{int(me):,} (not used in training)",
                 fontsize=14, fontweight="bold", y=0.985)
    fig.text(0.5, 0.925, f"{n} reads: {counts['footprint']} footprinted, {counts['open']} open, "
             f"{counts['nucleosome']} nucleosome-covered at the motif (dotted lines); both models seed 919",
             ha="center", fontsize=11, color="#444444")
    h1 = [Patch(color=scol[k], label=f"{k} read") for k in ["footprint", "open", "nucleosome"]] + \
         [Line2D([], [], color="#1a1a1a", lw=1.5, ls="--", label="ENCODE bulk CTCF")]
    h2 = [Patch(color=in_cols[2], label="accessible patch (input)"),
          Patch(color=in_cols[3], label="nucleosome (input)"), Patch(color=in_cols[4], label="m6A call (input)"),
          Patch(color=in_cols[5], label="FIRE patch (input)")]
    fig.legend(handles=h1, loc="lower center", bbox_to_anchor=(0.5, 0.045), ncol=4, handlelength=1.3,
               columnspacing=1.6)
    fig.legend(handles=h2, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=4, handlelength=1.3,
               columnspacing=1.6)
    os.makedirs(OUT, exist_ok=True)
    for ext_ in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"ctcf_locus.{ext_}"), dpi=300)
    print("wrote", os.path.join(OUT, "ctcf_locus.png"))


if __name__ == "__main__":
    {"extract": extract, "plot": plot}[sys.argv[1]]()
