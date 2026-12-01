# 29 Nov: the sealed test

The sealed test was scored once, on chr19 with HCT116 + MCF-7, following `sealed_test_protocol.md` (frozen 27 Nov;
P1 dropped on 28 Nov, before any chr19 output, change log §9). No model, cell or chromosome here entered a decision.
Models, fiber terms and readouts are as in `Nov_27.md` ("Models", "Fiber terms") and the protocol §3–5.

- **Jobs (nibi):** training `2026-11-28_00`–`20`; scoring `2026-11-28_24`–`97` (74 jobs), with the Rules-S evals
  rerun as `2026-11-29_00` / `_01`. The first Rules-S evals failed at start: `score_sealed.sh` didn't pass
  `EPOCH=3`, so the eval looked for a checkpoint Rules-S never writes.
- **Dry run** on dev pair A (chr21) with the dev models, before scoring: every readout was read correctly.
- **Analysis:** `plots_code/sealed/` (`sealed_evals.py`, `sealed_molecules.py`), outputs in `plots/sealed/`
  (`log_evals.txt`, `log_molecules.txt`, tables per readout).
- **Bug fixed after scoring, before reading (protocol §7.6):** for 4 runs, two eval jobs of the same run started in
  the same second. `eval.py` then gives the second output dir a `_2` suffix, and the analysis's dir lookup
  (`common.run_dirs`) didn't match it, so a few seeds were missing in the first pass (R1a-S seed 919's mixture eval
  and controls among them). After the fix every run has all its seeds. **No verdict changed.** The first pass is kept
  as `plots/sealed/log_evals_before_dirfix.txt`.

**Models** (all trained on HCT116 + MCF-7 unless noted):
- **R1a-S** is the model under test: balanced 0.5 mixtures, mixture track only (3 seeds).
- **Pair-S:** each cell's own track, the ceiling (3 seeds).
- **MLP-S:** hand-crafted features (3 seeds).
- **Rules-S:** fixed rules (1 run).
- **DEV4NF:** the 4 dev cells' own tracks, applied without retraining (2 seeds).
- **R1a-A / R1a-B:** the dev R1a models (GM12878 + HepG2, K562 + H1), applied without retraining; secondary, 3 seeds
  each.

## 1. Primary endpoints

"Clear" means |Δ| > 2 SE over seeds and every pairing of seeds has the same sign (protocol §4).

| # | Claim | Result | Numbers |
|---|---|---|---|
| P2 | C1: separates the two cells' molecules | **PASS** | fiber-origin AUC 0.598 (Δ +0.098, SE 0.003); random split 0.498 (HCT116) / 0.501 (MCF-7) |
| P3 | C2: beats a pretrained model (DEV4NF) | **FAIL** | AUC +0.008 (SE 0.005), differential r +0.006 (SE 0.010), neither clear |
| P4 | C3: mixture supervision costs little vs Pair-S | **PASS** | own-track r 0.611 vs 0.611 (HCT116), 0.551 vs 0.553 (MCF-7); mixture r 0.647 vs 0.646 |
| P5 | C4: the network beats simpler models | **PASS** | mixture r +0.126 vs MLP-S (SE 0.012), +0.292 vs Rules-S |
| P6 | C5: CTCF footprint effect | **PASS** | seed-mean median +1.05 (p 3e-94, 609 sites) / +1.08 (p 1e-85, 529 sites); 3 of 3 seeds in both cells |
| P7 | C5: X inactivation of the active marks | **PASS** | ATAC, H3K4me3, H3K27ac each pass in 3 of 3 cells (p ≤ 5e-26) |

The protocol expected P2–P5 and P7 to pass, and P6 to pass on the seed mean. Five of the six endpoints pass, P6 in
every seed. P3 fails, so under the protocol the claim "train on your own sample" falls back to "as good as a
pretrained model" on the single-fiber differential readouts.

## 2. P3 in context: when does a pretrained model transfer?

R1a-S is clearly above DEV4NF on bulk: own-track r +0.040 (HCT116), mixture r +0.038, sign accuracy +0.031, and
MSE in HCT116 (in MCF-7, DEV4NF and Pair-S have the lower MSE). The tie is only on fiber-origin AUC and differential r, the two readouts P3 uses.

**The sealed pair looks like a case where the pretrained model transfers well, and dev showed it often doesn't:**
- **Dev, unseen pairs** (`Nov_13_extended.md` §3, chr21): a model trained on one dev pair and applied to the other
  pair loses fiber-origin AUC compared with the models that saw the cells.
  - GM12878 + HepG2 → K562–H1: AUC 0.60 vs 0.67, sign accuracy 0.59–0.60 vs 0.80–0.83 (close to chance).
  - K562 + H1 → GM12878–HepG2: AUC 0.62 vs 0.64.
  - Own-track r drops by 0.05–0.10 in both directions.
  - Supervision type (mixture or own track) made no difference on the unseen pair. What mattered was having seen the
    cell types.
- **Sealed, the same comparison with the dev R1a models** (secondary readouts):

| Applied to HCT116 + MCF-7 | Trained on | AUC | Differential r | Own-track r, HCT116 / MCF-7 | Mixture r |
|---|---|---|---|---|---|
| R1a-S | HCT116 + MCF-7 (mixtures) | 0.598 | 0.263 | 0.611 / 0.551 | 0.647 |
| DEV4NF | GM12878, K562, HepG2, H1 (own tracks) | 0.590 | 0.257 | 0.571* / 0.528 | 0.608* |
| R1a-A | GM12878 + HepG2 (mixtures) | 0.596 | 0.266 | 0.589 / 0.537 | 0.623 |
| R1a-B | K562 + H1 (mixtures) | 0.559* | 0.181* | 0.419* / 0.370* | 0.441* |

\* = clearly below R1a-S.

- R1a-A transfers almost fully (no readout clearly below R1a-S), R1a-B doesn't (clearly below on every readout).
  - R1a-B's numbers include an untrained ATAC head (H1 has no ATAC target), which drags its means, but it is also
    clearly below on the other assays (e.g. own-track r for H3K4me1 0.70 vs 0.74, H3K9me3 0.45 vs 0.59, HCT116).
- Both HCT116 and MCF-7 are epithelial carcinoma lines. Among the dev cells, HepG2 is the epithelial carcinoma, and it
  is in both DEV4NF's and R1a-A's training set and not in R1a-B's. A likely reading, not tested here: **a pretrained
  model transfers when its training set happens to contain a cell type like the target**, and here it did.
- **Implication for the claim:** for an arbitrary tissue you can't know in advance whether a pretrained model's cells
  cover yours (dev: sign accuracy near chance on K562–H1). Training on the sample's own mixture covers its cell types
  by construction, costs nothing on bulk against own-track training (P4), and beats or matches the pretrained model
  here. One sealed pair cannot decide whether pretrained models usually transfer; a second sealed pair, or a target
  unlike any training cell, would.

## 3. Bulk and single-fiber readouts, all models

![Eval readouts per seed](../plots/sealed/evals/evals_main.png)

Means over assays, mean ± sd over seeds (`plots/sealed/evals/evals_table.tsv`; per assay in `evals_assays.png` and
`log_evals.txt`):

| Model | Own-track r, HCT116 / MCF-7 | Fraction of ceiling | Mixture r | AUC | Sign accuracy | Differential r |
|---|---|---|---|---|---|---|
| Rules-S | 0.342 / 0.300 | 0.39 / 0.35 | 0.355 | 0.543 | 0.527 | 0.129 |
| MLP-S | 0.500 / 0.429 | 0.58 / 0.51 | 0.521 ± .000 | 0.582 | 0.702 | 0.202 |
| **R1a-S** | **0.611 / 0.551** | **0.71 / 0.66** | **0.647 ± .022** | **0.598 ± .005** | 0.701 ± .012 | 0.263 ± .010 |
| Pair-S | 0.611 / 0.553 | 0.71 / 0.67 | 0.646 ± .007 | 0.602 ± .002 | 0.719 ± .008 | 0.270 ± .008 |
| DEV4NF | 0.571 / 0.528 | 0.66 / 0.64 | 0.608 ± .014 | 0.590 ± .007 | 0.671 ± .006 | 0.257 ± .012 |
| R1a-A | 0.589 / 0.537 | 0.69 / 0.65 | 0.623 ± .013 | 0.596 ± .001 | 0.697 ± .005 | 0.266 ± .004 |
| R1a-B | 0.419 / 0.370 | 0.49 / 0.46 | 0.441 ± .051 | 0.559 ± .020 | 0.613 ± .038 | 0.181 ± .031 |

- **R1a-S = Pair-S on bulk** (|Δ| ≤ 0.003 on own-track and mixture r), as on dev.
- **The cost of mixture supervision on the single-fiber readouts is smaller than on dev:**
  - sign accuracy −0.017 (SE 0.008, clear), differential r −0.007 (not clear), AUC −0.003 (not clear);
  - on dev, Pair was clearly ahead on sign accuracy (+0.042 / +0.055) and differential r (+0.029 / +0.056) on both
    pairs (`Nov_27.md` §3).
- **The ladder holds:** Rules-S < MLP-S < R1a-S on every readout except sign accuracy (MLP-S = R1a-S, 0.702 vs
  0.701).
- **R1a-S's seed 2 is its weakest** (own-track r 0.587 vs 0.622–0.624 in HCT116, AUC 0.593 vs 0.599–0.603); seeds
  919 and 3 agree closely.
- **H3K9me3:** R1a-S own-track r 0.59 / 0.55, far above dev's ≤ 0.35 outside HepG2 (protocol §6 guessed chr19's ZNF
  clusters might make it easier).

## 4. Controls (R1a-S, 3 seeds)

| Control | Readout | Value |
|---|---|---|
| Random split (each cell's library in two halves by read name) | AUC, HCT116 / MCF-7 | 0.498 / 0.501 (seeds within ±0.002) |
| Shuffle (each mini tile's fibers from another chr19 tile) | AUC, unshuffled → shuffled | 0.595 → 0.488 |
| | differential r | 0.258 → 0.000 |
| | own-track r, HCT116 / MCF-7 | 0.61 / 0.55 → 0.06 / 0.07 |
| Mixture floor (former P1) | mixture track's r with the own track, HCT116 / MCF-7 | 0.891 / 0.855 |
| | partial r of the prediction with the own track, given the mixture track | 0.166 / 0.085 |

- **Random split** is at chance, so the AUC in P2 is not a library artifact.
- **Shuffle:** all three readouts fall to near zero, own-track r included. The protocol expected own-track r to fall
  less, since the DNA still carries the locus; the dry run showed the same full drop. The predictions are driven by
  the fibers, and the DNA alone carries almost no locus information for the model.
- **Floor:** the measured mixture track is an oracle (most bulk signal is shared between the cells), which is why P1
  was dropped. The partial r is positive in both cells, so R1a-S's predictions carry each cell's own signal beyond
  what the mixture explains, more in HCT116 than in MCF-7.

## 5. CTCF footprints and CpG methylation

![CTCF footprints, R1a-S seed 919](../plots/sealed/ctcf/ctcf_footprints_sR1a.png)

**P6** (H1 = footprint − open pred CTCF at bound sites, seed mean; `ctcf_P6.tsv`): +1.05 in HCT116 and +1.08 in
MCF-7, and every R1a-S seed passes. The protocol expected single seeds might lose the effect (2 of 24 dev runs did);
none did here.

Per-site medians per seed (`log_molecules.txt`, "H1 / H2 / H3"):

| Model | H1, HCT116 (per seed) | H1, MCF-7 (per seed) |
|---|---|---|
| R1a-S | 0.62 / 1.47 / 1.01 | 0.69 / 1.44 / 1.08 |
| Pair-S | 1.13 / 0.81 / 0.86 | 1.18 / 0.91 / 0.89 |
| DEV4NF | 0.55 / 0.67 | 0.69 / 0.80 |
| R1a-A | 0.61 / 0.67 / 0.30 | 0.70 / 0.81 / 0.46 |
| R1a-B | 0.38 / 1.17 / 0.11 | 0.48 / 1.24 / 0.17 |
| MLP-S | −0.11 / −0.12 / −0.15 | −0.13 / −0.14 / −0.18 |
| Rules-S | 2.11 | 2.20 |

- **MLP-S has no footprint effect** in any seed, as on dev, although its features include footprint summaries.
- **Rules-S has the largest effect,** by construction: one of its fixed rules raises CTCF on footprinted fibers at
  the motif. Its bulk is far below every trained model (§3).
- H2 (the CTCF effect beyond the ATAC effect) is positive in every run (smallest for MLP-S, 0.24–0.31), and H5
  (bound > unbound at matched motif score) is 1.0 for every run.
- **CpG flips at bound sites** (accessible fibers, in silico): methylating the motif's CpGs lowers pred ATAC, CTCF
  and H3K4me3, and unmethylating raises them, with p < 0.01 in every run of every trained model (R1a-S −0.40 / −0.14 /
  −0.11 on methylation, HCT116). Flips 1 kb away change nothing (|Δ| ≤ 0.013). Rules-S has no CpG rule, so it doesn't
  respond. R1a-B's ATAC response is meaningless (untrained head).

## 6. Poised and Polycomb tiles

`plots/sealed/poised/` (`poised_M1.png`–`poised_M3_C.png`); classes as in `Dec_04.md` §1, on chr19.

- **Open vs closed fibers at poised tiles:** open fibers get more predicted H3K4me3 in every model (R1a-S median
  +0.29 in HCT116, +0.37 in MCF-7). HCT116 has only 14 poised tiles, and not every R1a-S seed reaches p < 0.01 there
  (worst seed p 0.07); MCF-7 (39 tiles) passes in every seed.
- **Methylated vs unmethylated closed fibers at Polycomb tiles:** methylated fibers get less H3K27me3 in every
  trained model (R1a-S −0.21 / −0.19, p < 0.001 in both cells). This is the dev rule "methylated → little H3K27me3".
- **Class separation** (M1, R1a-S): H3K27me3 Polycomb > active AUC 0.99 and H3K4me3 active > Polycomb 0.99 in both
  cells. The protocol's expected failure of the Polycomb readouts in the heavily methylated HCT116 did not happen at
  this level.

## 7. X inactivation (XI cells: HG008_3E4, GM25455, HEK293T)

Block-phased, silenced CGI promoters, Xa − Xi of the prediction per gene, seed mean (`plots/sealed/xi/`).

| Mark | GM25455 | HEK293T | HG008_3E4 |
|---|---|---|---|
| ATAC | +0.51 (n 172) | +1.02 (n 207) | +1.13 (n 280) |
| H3K4me3 | +1.45 | +2.40 | +2.77 |
| H3K27ac | +0.74 | +1.33 | +1.47 |
| H3K27me3 | −0.13 | −0.36 | −0.11 |
| H3K9me3 | −0.07 | −0.15 | −0.09 |

R1a-S medians; every entry has p < 1e-16 and the expected sign (active marks higher on the active X, repressive marks
higher on the inactive X).

- **P7 passes in all 3 cells for all 3 active marks,** and so does every other model's active marks except R1a-B's
  ATAC (untrained head).
- **H3K27me3 on the inactive X, an expected failure (protocol §6), did not fail** for the models trained on HCT116 +
  MCF-7: R1a-S, Pair-S and MLP-S predict more H3K27me3 on the inactive copy in all 3 cells (MLP-S in 2). The models
  trained on dev cells still get it backwards: DEV4NF, R1a-A and R1a-B predict it higher on the active copy, as every
  dev model did. So this failure depends on the training cells, not on the architecture or the supervision.
- **Nulls:** chr21 promoters with a random orientation per block stay at |median| ≤ 0.09 for every model and mark.
- **Escape control:** |HP1 − HP2| is larger at silenced genes than at escape genes + PAR for the active marks
  (one-sided p < 0.05 in every run but one: R1a-A seed 2, GM25455, H3K27ac, p 0.06). For H3K9me3 / H3K27me3 it
  misses in some GM25455 runs (R1a-S: H3K9me3 in seeds 919 and 3).
- GM25455 shows the smallest active-mark effects in every model.

## 8. The expected failures (protocol §6), checked

| Expected | Outcome |
|---|---|
| H3K27me3 on the inactive X predicted higher on the active copy | **Not for the sealed-trained models** (correct direction); still true for the dev-trained models |
| H3K27me3 where methylation and Polycomb coincide (HCT116) may fail | Class separation 0.99; methylated fibers get less H3K27me3, as on dev |
| H3K9me3 the hardest assay | r 0.59 / 0.55 on chr19, much easier than dev's chr21 |
| Single seeds may lose the CTCF footprint effect | No seed lost it |

## 9. What the sealed test says

- **Holds on unseen cells and an unseen chromosome:** C1 (molecule separation, P2), C3 (mixture supervision costs
  nothing on bulk, P4), C4 (the network beats rules and an MLP, P5) and C5 (CTCF footprints, X inactivation, P6 and
  P7; plus CpG flips and poised splits as secondary readouts).
- **C2 is not shown here:** on HCT116 + MCF-7 the pretrained DEV4NF ties R1a-S on the single-fiber differential
  readouts, while R1a-S is better on bulk. Dev and the R1a-B comparison show that transfer depends on the training
  cells. The paper claim becomes "training on the sample's own mixture is at least as good as a pretrained model, and
  doesn't depend on the pretrained cells covering the sample", not "always better".
- **Mixture supervision cost less on the single-fiber readouts than on dev** (sign accuracy −0.017, differential r
  not clear).

## 10. Added after scoring: R1a+F-S, the ladder's top rung (30 Nov)

**Not part of the frozen test.** R1a+F-S (the R1a network with the 31 hand-crafted features as extra input channels,
`model23`, 3 seeds, HCT116 + MCF-7 mixtures) was added on 29 Nov, after the chr19 scoring, to complete the ladder
on the sealed pair. The protocol change log records it, with the prediction from dev written before training:
equal to R1a-S within noise on bulk, CTCF footprint effect the same or slightly weaker. Training `2026-11-29_04`–`06`
(15 epochs, 2:22 each), scoring `2026-11-30_00`–`11`, analysis rerun over every model (`_12`); the primary endpoints
are unchanged (the previous logs are kept as `plots/sealed/log_*_before_r1af.txt`).

**Both predictions held.**

| Readout | R1a+F-S | R1a-S | Δ (SE), clear? |
|---|---|---|---|
| Own-track r, HCT116 / MCF-7 | 0.622 / 0.558 | 0.611 / 0.551 | +0.010 (0.012) / +0.007 (0.010), no |
| Mixture r | 0.659 | 0.647 | +0.012 (0.013), no |
| MSE, HCT116 / MCF-7 | 0.203 / 0.225 | 0.203 / 0.234 | +0.000 / −0.009 (0.004), no |
| Fiber-origin AUC | 0.596 | 0.598 | −0.003 (0.003), no |
| Sign accuracy / differential r | 0.707 / 0.258 | 0.701 / 0.263 | +0.006 / −0.004, no |
| CTCF footprint H1, seed mean (HCT116 / MCF-7) | +0.90 / +0.94 | +1.05 / +1.08 | slightly weaker; every seed passes (0.81–0.93 / 0.88–1.00) |

- **Bulk:** no difference is clear on any readout (|Δ| ≤ 0.012), as on dev (|Δ| ≤ 0.011).
- **CTCF footprints:** slightly weaker than R1a-S, as on dev, and steadier across seeds (R1a-S 0.62–1.47).
- **X inactivation:** all 15 expected directions pass (5 marks × 3 cells, seed mean), H3K27me3 on the inactive X
  included (−0.13 / −0.45 / −0.20), like R1a-S.
- **CpG flips:** the same directions, somewhat smaller for ATAC and CTCF (methylating the motif: ATAC −0.29 vs −0.40,
  CTCF −0.12 vs −0.14, HCT116); flips 1 kb away stay small (≤ 0.020).
- **Poised / Polycomb:** open − closed H3K4me3 +0.55 / +0.60 (R1a-S +0.29 / +0.37, MLP-S +1.42 / +1.54);
  methylated − unmethylated H3K27me3 −0.27 / −0.23.

**Reading:** the features add nothing the network doesn't already get from the fibers and the DNA, on the sealed
pair as on dev. The ladder now holds on the sealed pair end to end: Rules < MLP < network = network + features.
