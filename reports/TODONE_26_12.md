# Done, December 2026

What was finished, newest first: a new item goes on top. One file per month (`TODONE_YY_MM.md`). Each item says
what was done, the result in a line, and where the details are. Open work stays in `TODO.md`. November:
`TODONE_26_11.md`.

## 26 Dec

- **m6A and CpG colours swapped to the Fiber-seq convention** (checked against the papers in
  `SFU/2026M/Directed Reading/Lit`: m6A is purple in Stergachis 2020 Fig. 2E, fibertools Jha 2024 Fig. 1G and FIRE
  Vollger 2024 Fig. 1a; FIRE draws mCpG dark brown). In `plots_code/paper_figs/style.py`: m6A is now pink
  (`#CC79A7`) and methylated CpG dark (`#1a1a1a`); they were the other way round. Knock-on fixes so nothing collides:
  the X-inactivation active copy is lighter grey (the inactive copy follows the CpG colour), the "No FIRE" and
  "m6A + CpG" ablations moved to mid greys (black is now CpG), `ctcf_locus.py` paints FIRE pale orange so the pink
  m6A stays legible over it, `examples.py` draws H3K4me1 in brown, and `cpg_flip.py` outlines the CTCF motif instead
  of filling it black. Everything with local data was re-rendered into `plots/26_dec_11/`.
- **Still to re-render on nibi:** the paper's Figure 1 (`plots_code/paper_figs/fig1.py`, read glyphs) and Figure 3
  (`fig3.py`, X-copy colours), then rebuild `reports/paper/final_paper.pdf`. Both fail on the local Python (its
  numpy cannot read the pickled npz arrays; its matplotlib lacks `set_ticks(linespacing=)`).

## 12 Dec

- **Paper appendix finished** (`reports/latex/final_paper.tex`, PDF in `reports/paper/`): biology background with an
  assay table, data (Fiber-seq libraries, ENCODE accessions and selection rule, windows, test targets), the rules and
  31 features, input ablations (bulk and CTCF footprints, both seeds), development results on both pairs, and the
  block-phasing Xi call with its GM12878 validation. No TODOs left in the paper.
- **CpG-flip control is 1.5 kb from the motif, not 1 kb:** the sealed jobs use `molecule_predict.py`'s default
  `--perturb_shift 1500`. Fixed in the paper's results text and in `cpg_flip.py` (figure re-rendered).

## 10 Dec

- **Dec 11 deck revised after feedback:** less text, more figures. New figures: a mean-over-assays column in the
  bulk per-assay plot, an X-inactivation schematic (`xi_schematic.py`) and a CpG-flip figure (`cpg_flip.py`), all in
  `plots/26_dec_11/`. Slides reworded: model input, mixture setup, models compared (now a table), replicate ceiling
  (no numbers, with how r and the ceiling are computed), what "passes a test" means. Speaker notes removed.
- **SMIF+features fails the CpG-flip test on one seed:** seed 919's predicted CTCF ignores the CpG edit (−0.005 /
  +0.017) while seeds 2 and 3 drop clearly (−0.09 to −0.27); its ATAC and H3K4me3 still respond. The features are
  computed from the edited reads, so it is not an artifact (`plots/sealed/cpg/cpg_C.tsv`).

## 9 Dec

- **Dec 11 presentation:** deck SMIF-Dec26 (Google Slides, link in `Dec_11.md`). Covers the method, the input
  ablation, the comparison with other models (bulk, replicate ceiling, per-molecule tests), discussion and
  single-molecule examples. Its figures are made by `plots_code/26_dec_11/` into `plots/26_dec_11/`.
- **Single-molecule examples of every model:** job `2026-12-09_00_molecules_examples` (nibi) ran `molecule_predict.py`
  for SMIF-mix, SMIF-own, pretrained, Features+MLP and Rules on 17 chr19 loci, with the same reads for every model.
  Figures are in `plots/26_dec_11/examples/`, data in `plots/26_dec_11/data/`.
- **`Dec_11.md` is now the project map:** where the data, trained models, results, analysis outputs and code live on
  nibi, and how to reuse them.

## 1 Dec

- **R1a+F-S on the sealed pair (added after scoring):** trained on nibi `2026-11-29_04`–`06` (3 seeds, 15 epochs),
  scored `2026-11-30_00`–`11`, analysis rerun over every model (`_12`). Both dev predictions held: equal to R1a-S on
  bulk (|Δ| ≤ 0.012, nothing clear), CTCF footprint slightly weaker (+0.90 / +0.94 vs +1.05 / +1.08, every seed
  passes); passes every biology test (XI 15 of 15 directions). Primary endpoints unchanged. The ladder holds on the
  sealed pair: Rules < MLP < network = network + features. `Nov_29_sealed.md` §10, `Nov_30.md` (bulk table).
