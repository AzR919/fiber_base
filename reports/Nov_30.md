# 30 Nov: one locus, different fibers (CTCF and X inactivation)

**Summary.**
- **Same locus, different fibers, different predictions.** At bound CTCF sites, R1a-S (trained on the HCT116 + MCF-7
  mixture only) gives footprinted fibers ~1 unit more predicted CTCF than open fibers at the same site (median per
  site +1.04 / +1.08; every site and seed in the single-site figures). At silenced X promoters in three unseen female
  lines, it gives the active copy's fibers ~2 units more H3K4me3 than the inactive copy's (median per gene +2.09, 88%
  of 659 genes).
- **Across models** (§4): R1a-S has the largest effects of the trained networks on both tests, level with the model
  trained on each cell's own track (Pair-S), so mixture supervision costs nothing here either. The models trained on
  the dev cells (DEV4NF, R1a-A, R1a-B) show half to two-thirds of the CTCF effect, and get H3K27me3 on the inactive X
  backwards in 2 or 3 of the 3 cells.
  The MLP on hand-crafted features gets X inactivation but no CTCF footprint at all; the fixed rules get the largest
  CTCF effect by construction and the weakest everything else.

Figures for the paper showing that the model's prediction follows each fiber's own input, even at the same locus.
They are separate from the sealed test (`Nov_29_sealed.md`, scored once on 29 Nov) and change none of its readouts;
they only reuse its trained models and cells after scoring:
- **Model:** R1a-S, `model16` trained on balanced 0.5 mixtures of HCT116 + MCF-7 only (never on either cell's own
  track), 3 seeds.
- **CTCF (§1–2):** HCT116 and MCF-7 fibers at chr19 CTCF motif sites. Fiber states at the motif as in
  `Nov_20_figs.md`: footprint = accessible with the motif protected, open = accessible and unprotected, nucleosome =
  nucleosome-covered. Bound = a CTCF peak in that cell; sites with no short-read data (holes) are left out.
- **X inactivation (§3):** fibers of three unseen female lines with an inactive X (HG008_3E4, GM25455, HEK293T; no
  ENCODE tracks needed) at silenced X promoters; which copy is inactive is called per phase block as in the sealed
  test.

Code in `plots_code/26_nov_30/`, figures in `plots/26_nov_30/` (PNG and PDF).

## 1. Every fiber at every bound site

![Predicted CTCF per molecule](../plots/26_nov_30/ctcf_molecules.png)

`ctcf_figure.py`; per-fiber predictions from the existing molecule runs, averaged over the 3 seeds per fiber.
- **Left:** one bound site per cell; each dot is a fiber. The dashed line is the mean over all its fibers, the single
  value one bulk number per site would give every molecule.
  - The site is chosen by rule, not by eye: among sites with ≥ 15 footprint and ≥ 15 open fibers, the one whose
    footprint − open difference is closest to the median.
- **Middle:** every fiber at the cell's bound sites (HCT116 52 K fibers over 1,041 sites, MCF-7 33 K over 914).
  Median predicted CTCF: footprint ~3.1, open ~1.5, nucleosome ~0.6.
- **Right:** per site, mean(footprint) − mean(open) (sites with ≥ 3 fibers in each): median +1.04 in HCT116
  (609 sites, Wilcoxon p 3e-94) and +1.08 in MCF-7 (529 sites, p 1e-85).

## 2. Single sites

![HCT116 bound site 1806](../plots/26_nov_30/loci/ctcf_HCT116_ctcf_bound_1806.png)

**Setup:**
- **Sites** (`select_loci.py`): picked from measured fiber states only, never from predictions, so the choice can't
  favour the model.
  - Per cell, the 3 bound sites with the most fibers in the smaller of the footprint / open groups, so both are well
    populated.
  - One unbound motif (no peak in either cell) with the most accessible fibers, as a control.

  | Cell | Bound sites (footprint / open / nucleosome fibers) | Unbound control |
  |---|---|---|
  | HCT116 | 1754 (45 / 45 / 4), 1806 (56 / 45 / 8), 1293 (42 / 39 / 5) | 1240 (3 / 68 / 4) |
  | MCF-7 | 553 (36 / 40 / 7), 1290 (32 / 45 / 3), 737 (28 / 33 / 8) | 1240 (1 / 46 / 2) |
- **Per-bp predictions:** job `2026-11-29_02_molecules_loci_sealed` (`molecules_loci.sh`, `molecule_predict.py
  --save_arrays`), R1a-S in its 3 seeds.
- **Figures** (`ctcf_loci.py`): per site, the fibers sorted by state; left the measured input, right R1a-S's
  predicted CTCF (seed 919), row by row the same fiber; underneath, the mean per state (measured m6A rate; predicted
  CTCF with the cell's ENCODE bulk CTCF). The figures show only the fibers present in all three seed runs, so the
  counts are a little below the selection table's (e.g. 53 / 44 at site 1806).
  All sites: `plots/26_nov_30/loci/ctcf_<cell>_<site>.{png,pdf}`.

![Mean predicted CTCF over the motif per state, every site and seed](../plots/26_nov_30/loci/ctcf_loci_summary.png)

**What they show:**
- **Bound sites:** footprinted fibers get more predicted CTCF over the motif than open fibers in all 18 site × seed
  cases (+0.5 to +2.3); nucleosome-covered fibers get the least.
- **Shape:** footprinted fibers get a ~200 bp block of CTCF centred on the motif, close to the bulk level; open
  fibers at the same locus get a lower, flat band. Same locus, same model: the prediction follows each fiber's own
  input.
- **Unbound control:** every fiber gets the same low CTCF (~1.3), with no difference between states. That matches
  HCT116's bulk at this motif (1.2) but is above MCF-7's (0.1): an accessible motif gets some CTCF even without a
  peak.
- **Seeds:** seed 3 gives the sharpest footprint contrast, seed 2 the weakest; the direction is the same in all
  three.

## 3. X inactivation: one gene, two copies

![Predicted H3K4me3 per molecule, active vs inactive X copy](../plots/26_nov_30/xi_molecules.png)

`xi_figure.py`; per-fiber predictions from the existing XI molecule runs, averaged over the 3 seeds per fiber.
- **Setup:** at a silenced X promoter with a CpG island, the inactive copy is CpG-methylated and closed and the
  active copy is not, in the same cell. Which haplotype is the inactive X is called per HiPhase block from the other
  silenced promoters' methylation (the tested gene left out), as in the sealed test; genes need an Xi call and ≥ 5
  fibers on each copy. The three cells are pooled in the figure; the Xi call stays per cell and block.
- **Left:** every fiber at 659 silenced promoters (gene × cell): median predicted H3K4me3 ~3.1 on the active copy,
  ~0.35 on the inactive copy.
- **Right:** per gene, active − inactive copy: median +2.09, 88% of genes above 0, Wilcoxon p 4e-89.

| Cell | Genes | Fibers | Active − inactive copy, median per gene | Genes > 0 | Wilcoxon p |
|---|---|---|---|---|---|
| HG008_3E4 | 280 | 10,516 | +2.77 | 90% | 7e-39 |
| GM25455 (LCL) | 172 | 7,100 | +1.45 | 92% | 7e-28 |
| HEK293T | 207 | 16,684 | +2.40 | 83% | 2e-26 |
| all three | 659 | 34,300 | +2.09 | 88% | 4e-89 |

## 4. Comparison between models

All numbers below come from the sealed test's existing outputs (`plots/sealed/ctcf/ctcf_P6.tsv`,
`plots/sealed/xi/xi_tests.tsv`, `plots/sealed/evals/evals_table.tsv`); nothing was rerun for this section. Each
model's per-molecule effect is the median over sites / genes of the seed-mean difference.

**The models:**

| Model | Network | Trained on | Seeds |
|---|---|---|---|
| R1a-S | `model16` | balanced 0.5 mixtures of HCT116 + MCF-7, mixture track only | 3 |
| Pair-S | `model16` | HCT116 and MCF-7, each fiber on its own cell's track (the ceiling) | 3 |
| MLP-S | MLP on 31 hand-crafted features | HCT116 + MCF-7 mixtures, as R1a-S | 3 |
| Rules-S | fixed rules per assay, calibration only | HCT116 + MCF-7 mixtures, as R1a-S | 1 |
| DEV4NF | `model16` | own tracks of the 4 dev cells (GM12878, K562, HepG2, H1); pretrained, not retrained | 2 |
| R1a-A | `model16` | GM12878 + HepG2 mixtures (dev); not retrained | 3 |
| R1a-B | `model16` | K562 + H1 mixtures (dev; no ATAC target); not retrained | 3 |

**CTCF: footprinted − open fibers at the same bound site** (predicted CTCF over the motif):

| Model | HCT116 (609 sites) | MCF-7 (529 sites) | Seeds with the effect (p < 0.01) |
|---|---|---|---|
| Rules-S | +2.11 | +2.20 | 1 / 1 (by construction: a footprint rule) |
| **R1a-S** | **+1.04** | **+1.08** | 3 / 3, both cells |
| Pair-S | +0.93 | +0.98 | 3 / 3 |
| DEV4NF | +0.63 | +0.74 | 2 / 2 |
| R1a-A | +0.55 | +0.67 | 3 / 3 |
| R1a-B | +0.54 | +0.63 | 3 / 3 |
| MLP-S | −0.13 | −0.15 | 0 / 3 (no footprint effect, although a footprint feature is an input) |

**X inactivation: active − inactive copy at silenced promoters** (median per gene, seed mean; HG008_3E4 / GM25455 /
HEK293T). Active marks should be higher on the active copy (> 0), repressive marks lower (< 0):

| Model | H3K4me3 | ATAC | H3K27ac | H3K27me3 (should be < 0) | Expected direction, of 15 (5 marks × 3 cells) |
|---|---|---|---|---|---|
| **R1a-S** | **+2.77 / +1.45 / +2.40** | +1.12 / +0.51 / +1.02 | +1.47 / +0.74 / +1.33 | −0.11 / −0.13 / −0.36 | 15 |
| Pair-S | +2.73 / +1.23 / +2.31 | +1.11 / +0.51 / +1.01 | +1.28 / +0.58 / +1.15 | −0.06 / −0.06 / −0.25 | 15 |
| MLP-S | +2.05 / +0.83 / +1.66 | +1.07 / +0.39 / +1.00 | +1.21 / +0.42 / +1.03 | −0.10 / +0.01 / −0.15 | 13 |
| Rules-S | +1.26 / +0.44 / +1.00 | +0.41 / +0.16 / +0.40 | +0.65 / +0.21 / +0.44 | −0.03 / −0.05 / −0.00 | 11 |
| DEV4NF | +1.63 / +0.62 / +1.49 | +1.08 / +0.46 / +1.04 | +1.09 / +0.40 / +1.02 | +0.30 / +0.16 / +0.08 | 12 |
| R1a-A | +1.57 / +0.58 / +1.20 | +1.03 / +0.46 / +0.93 | +1.40 / +0.42 / +1.08 | +0.19 / +0.12 / −0.10 | 13 |
| R1a-B | +2.33 / +1.05 / +2.19 | −0.06 / −0.01 / −0.12 | +0.97 / +0.44 / +1.11 | +0.09 / +0.09 / −0.17 | 10 |

"Expected direction" counts mark × cell cases with the expected sign and Wilcoxon p < 0.01 (the 5th mark, H3K9me3,
is in `xi_tests.tsv`). R1a-B's ATAC is meaningless: it was trained without an ATAC target.

**Bulk, for context** (from `Nov_29_sealed.md` §3; means over assays, chr19):

| Model | Own-track r, HCT116 / MCF-7 | Mixture r | Fiber-origin AUC |
|---|---|---|---|
| **R1a-S** | **0.611 / 0.551** | **0.647** | 0.598 |
| Pair-S | 0.611 / 0.553 | 0.646 | **0.602** |
| DEV4NF | 0.571 / 0.528 | 0.608 | 0.590 |
| R1a-A | 0.589 / 0.537 | 0.623 | 0.596 |
| R1a-B | 0.419 / 0.370 | 0.441 | 0.559 |
| MLP-S | 0.500 / 0.429 | 0.521 | 0.582 |
| Rules-S | 0.342 / 0.300 | 0.355 | 0.543 |
| R1a+F-S (added after scoring, 30 Nov) | 0.622 / 0.558 | 0.659 | 0.596 |

**The same, with the paper's names** (Rules = Rules-S, Features+MLP = MLP-S, SMIF = R1a, Pair = Pair-S, SMIF+features
= R1a+F, the R1a network with the 31 hand-crafted features as extra input channels, `model23`). SMIF+features is the
ladder's rung 4 (`Nov_27.md` §6); on the sealed pair it was added after the scoring (30 Nov, 3 seeds; protocol change
log, `Nov_29_sealed.md` §10).
Pearson r and MSE are against each cell's own ENCODE track (asinh fold change, the training target's units; MSE lower
is better); means over assays, then seeds. Per column, the best value is in bold and the second best underlined; a
tie at three decimals takes both places. Pair, the model trained on each cell's own track, is the ceiling.

*Sealed pair (HCT116 + MCF-7, chr19):*

| Model | Pearson r, HCT116 / MCF-7 | MSE, HCT116 / MCF-7 | Fiber-origin AUC |
|---|---|---|---|
| Rules | 0.342 / 0.300 | 0.299 / 0.275 | 0.543 |
| Features+MLP | 0.500 / 0.429 | 0.251 / 0.258 | 0.582 |
| SMIF | <u>0.611</u> / 0.551 | **0.203** / 0.234 | <u>0.598</u> |
| Pair | <u>0.611</u> / <u>0.553</u> | 0.206 / **0.219** | **0.602** |
| SMIF+features | **0.622** / **0.558** | **0.203** / <u>0.225</u> | 0.596 |

On the sealed pair SMIF+features is level with SMIF within noise on every readout (no difference clear; own-track r
+0.010 / +0.007, AUC −0.003), so its first place on Pearson r is not a real difference.

*Dev pairs, averaged (chr21; `plots/26_nov_27/ladder/ladder_long.tsv`, seed means; Pearson r and MSE over the 4 dev
cells GM12878, HepG2, K562, H1; AUC over the 2 pairs; SMIF+features at 3 seeds since 28 Nov):*

| Model | Pearson r | MSE | Fiber-origin AUC |
|---|---|---|---|
| Rules | 0.240 | 0.280 | 0.522 |
| Features+MLP | 0.353 | 0.256 | 0.612 |
| SMIF | <u>0.502</u> | <u>0.216</u> | <u>0.653</u> |
| Pair | **0.508** | **0.211** | **0.662** |
| SMIF+features | 0.495 | 0.220 | 0.636 |

SMIF is within 0.006 of Pair on Pearson r and within 0.015 on MSE; Pair's MSE is mostly a little lower (MCF-7 and
the dev average, not HCT116), since it trains on those exact tracks and so gets their scale right (`Dec_04.md` §2).

On dev, adding the features to the network changes nothing on bulk (|Δ| ≤ 0.011) and lowers the fiber-origin AUC,
clearly on pair B (−0.028, SE 0.005, every seed pairing) but not on pair A (−0.006).

**What the comparison shows:**
- **Mixture supervision costs nothing on the per-molecule tests.** R1a-S matches or slightly exceeds Pair-S, the
  model trained on each cell's own track, on CTCF (+1.04 vs +0.93) and on every X-inactivation mark, as on bulk.
- **Training on the sample's own cells helps the per-molecule effects.** The networks trained on HCT116 + MCF-7
  (R1a-S, Pair-S) show a CTCF effect 1.3–1.9× that of the models trained on the dev cells (DEV4NF, R1a-A, R1a-B),
  and the largest H3K4me3 difference in every XI cell. Only they get H3K27me3 on the inactive X right in all three
  cells; the dev-trained models get it backwards in 2 or 3 cells, as every dev model did on dev. (These are secondary
  readouts; the sealed test's primary comparison with DEV4NF, P3, used AUC and differential r and was a tie.)
- **The network is needed for the footprint.** The MLP on hand-crafted features reproduces X inactivation (13 of 15)
  but has no CTCF footprint effect in any seed. The fixed rules have the largest CTCF effect only because one rule is
  the footprint itself; they are far behind on X inactivation and bulk. These are checks of correctness, not a
  contest (`TODO_extended.md` §10).
