"""Shared style for the paper's figures (reports/latex/final_paper.tex, ACM acmtog template).

Sizes are the template's: full text width 510.3 pt (7.06 in), one column 243 pt (3.37 in). Draw figures at their
printed size, so 6-7 pt text is 6-7 pt on paper. Fonts: Arial (Windows' copy), embedded as TrueType in the PDF.
Colours have one meaning in every figure (Okabe-Ito palette, safe for colour-blind readers).

    import style; style.apply()
"""
import os

import matplotlib
from matplotlib import font_manager

FULL_W = 510.3 / 72          # in
COL_W = 243.1 / 72

# --- colours: one meaning each, in every figure ---
CELL = {"HCT116_200U": "#0072B2", "MCF_7_200U": "#D55E00"}       # cell A blue, cell B vermillion
CELL_NAME = {"HCT116_200U": "HCT116", "MCF_7_200U": "MCF-7"}
MIX = "#3a3a3a"              # the mixture's bulk track
BULK_FILL = 0.82             # grey level of an ENCODE track drawn as a filled area
# What Fiber-seq measures on a molecule. m6A pink/purple and 5mC dark follows the Fiber-seq papers: m6A is purple in
# Stergachis 2020 (Fig. 2E, "m6A-modified bases are marked in purple dashes"), in fibertools (Jha 2024, Fig. 1G) and
# in FIRE (Vollger 2024, Fig. 1a); FIRE draws mCpG dark brown (Fig. 1a,b). We keep the Okabe-Ito pink for m6A, which
# is colour-blind safe and stays clear of the purple used for the pretrained model, and near-black for 5mC.
FEATURE = {
    "m6A": "#CC79A7",            # methylated adenine (accessible base)
    "CpG": "#1a1a1a",            # methylated CpG (5mC)
    "CpG_un": "#d9d9d9",         # unmethylated CpG
    "MSP": "#009E73",            # accessible patch
    "nuc": "#b8b8b8",            # nucleosome
}
PRED = "#4d4d4d"             # a prediction drawn without a cell colour (e.g. the method schematic)
ASSAY_NAME = {"atac": "ATAC", "ctcf": "CTCF", "h3k4me3": "H3K4me3", "h3k27ac": "H3K27ac", "h3k4me1": "H3K4me1",
              "h3k36me3": "H3K36me3", "h3k27me3": "H3K27me3", "h3k9me3": "H3K9me3"}
ACCENT = "#0072B2"
HEAT_CMAP = "magma"
ASSAYS = ["atac", "ctcf", "h3k4me3", "h3k27ac", "h3k4me1", "h3k36me3", "h3k27me3", "h3k9me3"]   # display order

# models compared (Table 2): internal name -> paper name, colour, marker. SMIF family in greys, baselines in colour.
MODELS = ["R1a-S", "Pair-S", "R1a+F-S", "DEV4NF", "MLP-S", "Rules-S"]
MODEL_NAME = {"R1a-S": "SMIF-mix", "Pair-S": "SMIF-own", "R1a+F-S": "SMIF+features", "DEV4NF": "Pretrained",
              "MLP-S": "Features+MLP", "Rules-S": "Rules"}
MODEL_COL = {"R1a-S": "#111111", "Pair-S": "#9a9a9a", "R1a+F-S": "#111111", "DEV4NF": "#6a3d9a",
             "MLP-S": "#E69F00", "Rules-S": "#8c6d31"}
MODEL_MARK = {"R1a-S": "o", "Pair-S": "o", "R1a+F-S": "P", "DEV4NF": "D", "MLP-S": "s", "Rules-S": "v"}
MODEL_HOLLOW = set()        # markers drawn with a white face (none; open markers mean "fails" in Figure 3)

# a read's state at a CTCF motif; the two copies of an X-linked gene
STATE = {"footprint": "#1a1a1a", "open": FEATURE["MSP"], "nucleosome": FEATURE["nuc"]}
XCOPY = {"Xa": "#9a9a9a", "Xi": FEATURE["CpG"]}     # the inactive copy is the methylated one (dark, as 5mC)
XCELL_NAME = {"HG008_3E4": "HG008", "GM25455_LCL": "GM25455", "HEK293T_200U": "HEK293T"}
EXPECT_FILL = "#e9f3ee"      # background on the side of 0 that biology expects

FS = 6.5                     # body text
FS_SMALL = 5.5
FS_LABEL = 7
FS_PANEL = 9                 # panel letters
LW = 0.6


def _arial():
    root = os.environ.get("WINDIR", r"C:\Windows")
    for f in ("arial.ttf", "arialbd.ttf", "ariali.ttf", "arialbi.ttf"):
        p = os.path.join(root, "Fonts", f)
        if os.path.exists(p):
            font_manager.fontManager.addfont(p)
    return "Arial" if any(f.name == "Arial" for f in font_manager.fontManager.ttflist) else "DejaVu Sans"


def apply():
    matplotlib.use("Agg")
    matplotlib.rcParams.update({
        "font.family": _arial(), "font.size": FS, "axes.titlesize": FS_LABEL, "axes.labelsize": FS,
        "xtick.labelsize": FS_SMALL, "ytick.labelsize": FS_SMALL, "legend.fontsize": FS_SMALL,
        "axes.linewidth": LW, "xtick.major.width": LW, "ytick.major.width": LW, "xtick.major.size": 2,
        "ytick.major.size": 2, "lines.linewidth": 0.9, "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 600,
        "figure.dpi": 150, "legend.frameon": False, "mathtext.fontset": "custom", "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
    })


def panel_letter(fig, x, y, s):
    """Bold lower-case panel letter at figure coordinates (x, y), top-left anchored."""
    fig.text(x, y, s, fontsize=FS_PANEL, fontweight="bold", ha="left", va="top")


def save(fig, name, out="reports/figures/paper_figs"):
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, f"{name}.pdf"))
    fig.savefig(os.path.join(out, f"{name}.png"), dpi=600)
