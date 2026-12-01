# TODO

Current plan only. Details, the test catalogue (T1–T11), the comparison ladder, the implementation list, the
backlog, ideas and the registry of trained models are in `TODO_extended.md`. Results go in the dated reports. What
has been finished, newest first: `TODONE_26_11.md` (one file per month).

## Now: the paper draft (user, 29 Nov)

Write the draft from the results we have. No new experiments before it (the ideas below wait).
- **Main claim:** per-molecule imputation of histone marks / TF binding from Fiber-seq is possible, and training on
  a sample's own mixture bulk is one way to do it. It is shown on perfect synthetic mixtures (two cell lines, 0.5
  share), validated on a sealed test (`Nov_29_sealed.md`) and by biology tests with a known answer (CTCF footprints,
  X inactivation, CpG flips, poised vs Polycomb).
- **Keep the story narrow** (user): one setting, one model (R1a), its references (Pair = ceiling, DEV4NF =
  pretrained, the ladder), so the reader sees what the method is. Don't add the ideas below to this paper.
- **Limitation, stated plainly:** only synthetic mixtures of two pure libraries at a 0.5 share, with two separate
  ChIP experiments; a real sample has many cell types at unknown shares and one ChIP. Proposed next step (follow-up
  paper or a later draft): a real mixed sample, e.g. the plant (Arabidopsis) data.
- **C2 wording after the sealed test:** training on the sample's own mixture is at least as good as a pretrained
  model and doesn't depend on the pretrained cells covering the sample (dev: transfer to an unseen pair drops to
  near-chance sign accuracy; sealed: R1a-B transfers poorly, DEV4NF / R1a-A well). Not "always better".
- **Per-fiber correctness:** no per-fiber ground truth exists; bulk readouts check that fibers add up to the bulk,
  fiber-origin AUC only needs to beat chance (a perfect AUC would erase real heterogeneity), and per-molecule claims
  rest on the biology tests (user, 28 Nov; protocol P1 / P3 notes).
- **Argument order (A: imputation possible, on own-track models; B: the mixture model matches them; C: network
  needed) and what each step shows:**
  `TODO_extended.md` §10.
- Material: reports `Sep_18.md` … `Nov_29_sealed.md`, `sealed_test_protocol.md`, `plots/`, the earlier drafts in
  `reports/latex/` (`proposal.tex`, `final_paper.tex`).
- **Before the results section: mark specificity per molecule (user, 30 Nov).** The strongest reviewer critique is
  "the model just relabels its inputs": open / unmethylated fibers get every active mark, closed / methylated ones
  every repressive mark (MLP and Rules pass most biology tests, and those tests' answers are tied to accessibility
  and methylation). Known biology says the marks should separate per molecule: on an open fiber at an enhancer,
  H3K4me1 / H3K27ac high but H3K4me3 low; at a promoter, H3K4me3 high.
  - **Design:** develop on dev (chr21, dev models), then apply once to the sealed cells (chr19, exploratory: the
    sealed test is already scored). Models: Pair, R1a, MLP, Rules, DEV4NF, R1a+F.
  - **Tiles:** active promoters (TSS ± 1 kb, H3K4me3 high in that cell) and distal enhancers (H3K27ac / H3K4me1 high,
    H3K4me3 low), per cell; per-fiber predictions of all 8 marks (`molecule_predict.py`).
  - **Readouts:** (1) within tiles, how many independent directions each fiber's 8-mark vector spans (principal
    components; one direction = a single "activity" axis scaled per mark); (2) on open fibers, the contrast
    H3K4me3 − H3K4me1, promoter vs enhancer, as an AUC per model and cell.
  - **Expected:** the networks separate the marks; Rules and MLP collapse to one axis. If the networks also collapse,
    the per-molecule claims in the paper narrow to "activity", and we need to know that before writing.
  - Second priority after it: the CTCF specificity test (footprints on other factors' motifs; separates the network
    from the Rules model).
- **Paper structure (30 Nov):** 1 problem and method (only mixture bulk exists in real samples; per-molecule
  predictions supervised through their average) → 2 bulk, all models (the molecules add up) → 3 per molecule, all
  models side by side (what "correct" can mean without ground truth; controls; biology tests; mark specificity) →
  4 the sealed test (protocol, endpoint table) → 5 discussion (pretrained vs own sample, limitations, plant data).
  Sections 2 and 3 each have the three beats: Pair works (feasible), R1a matches it (mixture enough), MLP / Rules
  fall short (network needed).

## Ideas, not now (29 Nov; for after the draft or the follow-up paper)

1. **Realistic mixtures:** unequal shares (e.g. 0.2 / 0.8, the `mix_range` machinery exists) and 3+ cells on the
   dev cells; then a real mixed sample with its own ChIP (plant data). Answers "does it work beyond a perfect 0.5
   pair?"
2. **Pretrained-transfer sweep (C2):** leave one cell out over all lines with ENCODE tracks; per target, a model
   pretrained on the others vs one trained on the target's own mixture. Shows how widely pretrained transfer
   varies against how steady own-mixture training is (the sealed test has one pair; dev two).
3. **External bulk baseline:** a sequence-to-function model (Enformer / Borzoi-style) on the same cells' bulk, to
   know where our bulk r stands. Frame bulk as a consistency check, not the contest (the shuffle control shows our
   model reads the fibers, not the DNA).

## Where we stand (29 Nov)

- **Pipeline:** ENCODE fold-change tracks, region files, cell-specific and pairwise loci, per-fiber predictions at
  target BEDs (`molecule_predict.py`, with in-silico CpG flips). Split v2: 4 dev cell types (GM12878, K562, HepG2,
  H1), 3 held out (H9, HCT116, MCF-7), Panc1 separately. Train chr20, validation chr22, evaluation chr21. Main
  cluster nibi from 28 Nov (fir's queue was ~3× longer); fir keeps the jobs already queued there.
- **Main model of the paper: R1a,** DEV4NF's network (`model16`, no FIRE) trained only on balanced 0.5 mixtures of
  two cells (`data36` GM12878 + HepG2, `data37` K562 + H1). Scope: two cells at a 0.5 share (user, 25 Nov). DEV4NF
  (own tracks of the 4 dev cells) is the pretrained reference, Pair (own tracks of the pair) the ceiling.
- **Done (details in `TODONE_26_11.md`):**
  - input ablations, ENCODE replicate ceiling, CTCF footprints and X inactivation at silenced CGI promoters
    (`Nov_13.md`, `Nov_20.md`);
  - the mixture recipe R1a and its seed noise, 3 seeds on both dev pairs (`Nov_27.md` §1–3);
  - CTCF × CpG methylation with in-silico flips (`Nov_27.md` §5);
  - the baseline ladder: rules, MLP on hand-crafted features, network, network + features (`Nov_27.md` §6);
  - poised vs Polycomb (`Dec_04.md` §1) and the bulk accuracy of every model (`Dec_04.md` §2);
  - sealed X-inactivation cells chosen (HG008_3E4, GM25455, HEK293T; §3);
  - **the sealed test, scored once on 29 Nov** (`Nov_29_sealed.md`): P2, P4–P7 pass, P3 fails (R1a-S ties DEV4NF
    on AUC / differential r, beats it on bulk); P1 dropped before scoring (protocol change log).
- **What the dev results said** (the sealed test confirmed all of it except R1a > DEV4NF, and fixed the H3K27me3-on-Xi
  failure for the sealed-trained models):
  - **Mixture supervision costs nothing on bulk:** R1a = Pair on own-track and mixture r, slightly above DEV4NF.
    On single-fiber differential signals (sign accuracy, differential r) Pair stays ahead; R1a is at DEV4NF's level.
  - **The network is needed:** +0.16 mixture r over an MLP on hand-crafted features, and the only model with CTCF
    footprints; adding the features to it changes nothing.
  - **The biology holds with mixture-only supervision:** CTCF footprints, X inactivation of the active marks, CpG
    methylation lowering active marks locally, and the split of poised regions into open (H3K4me3) and closed
    (H3K27me3) molecules. Some of these (the CpG effects) a simple MLP learns too.
  - **Known failures:** H3K27me3 on the Xi (predicted higher on the Xa) and H3K27me3 at H1's methylated Polycomb
    domains: every model has learned "methylated → little H3K27me3".
- **Still to keep in mind:**
  - Molecule readouts move 2–10× between training seeds (the CTCF footprint effect can vanish in one seed), so every
    claim uses 3 seeds.
  - The dev test set is not clean: the held-out cells and chr21 entered decisions. Hence the sealed test (§1,
    stage 4) on a fresh chromosome, run once.
- **The sealed test is done** (chr19, HCT116 + MCF-7; `sealed_test_protocol.md`, report `Nov_29_sealed.md`, jobs
  and steps in `TODONE_26_11.md` 27–29 Nov). Outputs on nibi (`results/26-11-28_*`, `26-11-29_*`, `plots/sealed/`).
  Nucleosome positioning at CTCF and the CTCF specificity test were left out of it (deferred).
  - **Added after scoring (29 Nov, user): R1a+F-S, done 1 Dec** (`Nov_29_sealed.md` §10: = R1a-S on bulk, passes
    every biology test). The ladder's top rung on the sealed pair (secondary, protocol
    change log with the dev prediction). Training on nibi `2026-11-29_04`–`06` (`CELL=s_hc`, 3 seeds), safety
    resumes `_07`–`_09`. Then: `ONLY=R1a+F-S START=<NN> bash plots_code/sealed/score_sealed.sh` (12 scoring jobs +
    the analysis), a marked section in `Nov_29_sealed.md`, and the model in `Nov_30.md`'s bulk table.

## 1. Main direction: the mixture-trained model (details: `TODO_extended.md` §2)

**The claim to sell.** In practice you can run Fiber-seq and ChIP on the same mixed sample (a tissue), but you
can't separate it into pure cell types. A model trained on that mixture's own bulk should still impute each
molecule correctly. Our unseen-pair result predicted it beats a model pretrained on other cells (DEV4NF), because
it has seen the sample's cell types; on the sealed pair it ties DEV4NF on the single-fiber readouts (P3 fails) and
beats it on bulk, so the paper says "at least as good, without depending on the pretrained cells" (29 Nov, above).

**Test hygiene, from now on:**
- Development: the 4 dev cell types; train chr20, validation chr22, development evaluation chr21 (and chrX for the
  X-inactivation test).
- Sealed test: the held-out cell types (HCT116, MCF-7, H9) on a fresh chromosome, never evaluated before:
  **chr19 (user, 27 Nov).** Protocol (endpoints, expected results, procedure): `reports/sealed_test_protocol.md`,
  **frozen 27 Nov** (D1 gap to Pair = cost; D2 seed mean + 2 of 3 seeds; Pair-S, MLP-S, Rules-S trained; shuffle
  control in).
- The test is run once, with the locked recipe, and reported whatever it shows. The earlier use of the held-out
  cells on chr21 is stated in the paper.

**The mixture recipe: R1a (decided 23 Nov,** `TODO_extended.md` §2b, "Result and decision").
- **What it is:** one fixed share for the whole sample (0.5 for a pair), each window's fiber stack balanced to
  exactly that share (up to 100 fibers; stacks under 10 are redrawn), the target unchanged
  (`mix_range: [0.5, 0.5]`, `mix_balance: true`; `data36`, `eval31`). It mirrors one real sample with one composition.
- **First run** (GM12878 + HepG2, seed 919, `model16`):
  - R1a matches R0 on the T3 readouts (AUC 0.653 vs 0.654, differential r 0.352 vs 0.330) and is equal or better
    on bulk, level with the pair model;
  - the CTCF and X-inactivation tests keep their direction in every model;
  - R1a's CTCF footprint effect is the smallest of the four (about 30–40% below DEV4NF). Across seeds, this ranking
    is within noise.
- **Seed noise** (24 Nov; 3 seeds, both dev pairs; `TODO_extended.md` §2b, "Seed noise"):
  - **bulk:** R1a = Pair on own-track r and on mixture r for both pairs; R1a is above DEV4NF on HepG2, H1 and the
    GM12878 + HepG2 mixture;
  - **T3:** Pair is clearly above R1a on sign accuracy (+0.04 / +0.055) and differential r (+0.03 / +0.056).
    There, R1a is at DEV4NF's level. The first run's "R1a ≈ Pair" was partly a lucky seed;
  - **biology:** CTCF H1 passes in 11 of 12 R1a seed × cell cases (Pair 10 of 12; one Pair seed has no
    footprint effect at all). XI holds in every model, with no clear differences;
  - **story:** mixture supervision costs nothing on bulk accuracy. On the single-fiber differential signals it
    reaches DEV4NF's level, not the pair model's;
  - R1a K562 + H1 has no ATAC target (H1 has no ATAC), so leave out its ATAC-based readouts.
- **R2 dropped** (one fixed share is enough). **R1b later, optional:** population target with multinomial counts,
  as a robustness check if a reviewer asks.
- **Scope of this paper (user, 25 Nov): two cell types at a 0.5 share only.** Real samples have more cell types at
  unequal, unknown shares. That is harder and goes to a follow-up paper; the paper says so. So no 3-cell mixtures
  (I28) and no other shares here.
- **Limitations, not runs:** synthetic mixtures combine two Fiber-seq libraries and two separate ChIP experiments;
  a real sample has one of each. Fixed 0.5 share of two cells (above).

**Stages:**
1. **Write the protocol and success criteria down before running: done, frozen 27 Nov**
   (`reports/sealed_test_protocol.md`).
2. **Seed noise: done (24 Nov),** see above. The success-criteria details (sign accuracy / differential r; CTCF
   per seed) are deferred: one problem run per set (user, 25 Nov).
3. **Recipe locked on the dev cells (25 Nov):** R1a, two cells, 0.5 share. No more dev pairs (user: they would not
   change the scheme). Before the final test: the hand-crafted baselines (§2) and the biology tests that also run
   on the held-out cells (§3).
4. **Final test, once:**
   - train with the locked recipe on the held-out mixture (HCT116 + MCF-7), 3 seeds;
   - score against each held-out cell's own track (used for scoring only) on the sealed chromosome;
   - compare with DEV4NF applied without retraining;
   - biology tests: CTCF footprints, CTCF × CpG and poised vs Polycomb on HCT116 / MCF-7 fibers; X inactivation
     on HG008_3E4, GM25455 and HEK293T (unseen lines with a clear Xi, §3).

**Comparisons:**
- mixture vs pair model with the same cells and channels: does mixture supervision lose anything?
- mixture vs DEV4NF: train on your sample, or use a pretrained model?
- floors: "bulk on every molecule", the library control, a random split of one library.

## 2. Comparison against simpler models (T11, details: `TODO_extended.md` T11)

**The ladder (25 Nov; rules, features and expected results in `TODO_extended.md` T11):**
0. floor: bulk on every molecule;
1. fixed rules per assay, calibrated; these may use annotations (CGIs, TSSs, gene bodies, repeats, CTCF motif);
2. a small MLP on simple per-position features from the fiber and the DNA only, no external annotations (user:
   comparable to the network);
3. the network (R1a);
4. the network + the rung-2 feature channels.

1 → 2 asks whether learning to combine the rules helps, 2 → 3 whether deep learning is needed, 3 → 4 whether the
network already captures what the rules know.

**Status (26 Nov): done, `Nov_27.md` §6** (rungs 2–4 with 3 seeds, rules 1 seed, both pairs; `ladder.py`).
- **2 → 3:** the network is needed: +0.16 mixture r on both pairs, clearly better AUC and differential r, and the only
  rung with CTCF footprints (the MLP has none, though a footprint feature is an input).
- **3 → 4:** the features add nothing; CTCF footprint effect slightly weaker with them.
- Rules help only where the annotation is the signal (H3K36me3 / gene bodies, H3K4me3 / CGIs), still below the
  network. The MLP shows the CpG-flip effect too, so section 5's claim doesn't separate the network from simple models.
- Rung-4 seed-3 evals done and `ladder.py --step summary` / `bulk_models.py` rerun (28 Nov, `TODONE_26_11.md`);
  shuffle control done in the sealed test (all three readouts fall to ~0). Open: the CTCF specificity test (at
  footprints on other factors' motifs a motif-free rule fires, but the network's CTCF should not); RepeatMasker for
  the H3K9me3 rule (user: decide after the results).
- On the CTCF footprint test the rules' CTCF is the footprint, the test's own label: a ceiling there, not a competitor.
- H3K36me3 with larger windows: not now (25 Nov); its poor pair-A result is likely a data limit, check the
  differential ceiling first.

## 3. Biological tests still open (T5)

**Which tests can run on the sealed test (25 Nov).** Without phasing: CTCF footprints, CTCF × CpG methylation,
poised vs Polycomb, nucleosome positioning at CTCF. X inactivation needs a female line with an Xi and haplotype
tags. Check over 19 Fiber-seq lines (`plots_code/26_nov_27/xi_cells_check.py`, `plots/26_nov_27/xi_cells/`):
- **Clear Xi, unseen by every model:** HG008_3E4 (chrX CGI promoters: 0.46 of fibers methylated, 76% of
  promoters bimodal, XIST unmethylated on one haplotype only, 1.00 vs 0.05), GM25455 LCL (0.34, 67%, 0.83 vs 0.27),
  HEK293T (0.28, 50%, 0.96 vs 0.28); GM25456 fibroblast weaker (0.25, 40%). These lines have Fiber-seq only
  (no ENCODE tracks), but XI needs only fibers and predictions, so they can be the sealed XI test.
- **Held-out pair:** HCT116 has no Xi (male; its chrX and chr21 are both hypermethylated). MCF-7 is partial and
  messy (0.27, 33% bimodal; XIST unmethylated on one haplotype, but few fibers). H9 has the Xi methylation but has
  mostly lost the unmethylated XIST (eroded Xi). Dev males / no Xi: K562, HepG2, H1.
- **Phasing:** the other lines have HiPhase blocks (PS), ~2–3 CGI promoters per block on chrX, not chromosome-wide
  like GM12878. The Xi haplotype has to be decided per block, e.g. from the other genes' methylation in the same
  block (leave the tested gene out).

**New tests to build on the dev cells, in order (25 Nov; the first three also run on the sealed test):**
1. **CTCF × CpG methylation** (prof): **done 25 Nov** (`Nov_27.md` §5). **Claim kept (user, 25 Nov): CpG
   methylation lowers active marks locally.** In-silico methylation of the motif ± 100 bp lowers pred CTCF, ATAC
   and H3K4me3 in every model and seed, mixture-trained R1a included; the same flips 1.5 kb away do ~nothing. A
   CTCF-specific effect can't be tested: the data show the methylation–binding link between sites but barely within
   a site, molecule by molecule (K562 only). Rerun on HCT116 / MCF-7 in the sealed test
   (`molecule_predict.py --perturb`).
2. **X inactivation with block phasing:** adapt the XI script to HiPhase blocks (Xi set per block, tested gene
   left out). Check it on GM12878 by pretending its phasing is in blocks, so the sealed run needs no new code.
   **Done 27 Nov** (`Dec_04.md` §3, `plots_code/26_dec_04/xi_blocks.py`): on GM12878 with the sealed cells' block
   layouts, the Xi call is right ≥ 0.995, the silenced-CGI result within 0.05 of chromosome-wide (+0.02 on average),
   coverage about half the genes (~200). The escape + PAR control (whose genes mostly get no call) is read without an
   Xi call, as |HP1 − HP2| silenced vs escape: passes for 5 of 5 marks in every run. Ready for the sealed cells.
3. **Poised vs Polycomb** (prof): genome fractions from bulk H3K4me3 / H3K27me3 (poised = +K4me3 +K27me3,
   Polycomb = −K4me3 +K27me3), then per fiber split by CpG and MSP; do pred K4me3 / K27me3 follow? H1 is the
   strongest dev case. **Defined 27 Nov** (`TODO_extended.md` T5g): 1 kb tiles, FC ≥ 2 marked / < 1 unmarked,
   tests D1–D2 (data), M1–M3 (model), C (CpG flips); DEV4NF, R1a, Pair, rules, MLP. **Done 27 Nov**
   (`Dec_04.md` §1): poised tiles are unmethylated CGIs with about half their fibers open; the networks give the open
   fibers H3K4me3 and the closed ones H3K27me3, and lower H3K27me3 on methylated fibers. Weak spot: H1's methylated
   Polycomb domains. Rerun on HCT116 / MCF-7 in the sealed test.
4. **Nucleosome positioning at CTCF** (prof): phased flanking nucleosomes on footprinted fibers; does pred CTCF
   follow? Needs per-position arrays (`--save_arrays`).
5. GM12878-only showcases: imprinted control regions per haplotype (H19/IGF2: CTCF on the unmethylated allele),
   Xi-specific CTCF (DXZ4, FIRRE).
6. Later / if time: m6A ↔ CpG prediction from each other (prof); training for seed-stable per-fiber predictions
   (prof's "identifiable models"; first, measure the agreement of per-fiber predictions between seeds); an adapter
   on a pilot chromosome for experiment-specific artifacts.

- **X inactivation follow-ups:**
  - restrict to genes expressed in GM12878 (RNA-seq): PTCHD1 suggests the H3K27me3 "failure" is partly
    non-expressed genes;
  - check the escape list against Tukiainen 2017;
  - H3K27me3 over gene bodies and Xi domains, not only promoters.
- **CTCF on chrX per haplotype:** footprint frequency on the Xa vs the Xi at chrX motifs, with DXZ4 / FIRRE as
  Xi-specific controls. H3K36me3 over gene bodies of silenced genes.
- **CpG:**
  - in-silico flips of a molecule's CGI CpGs (I21);
  - held-out methylation with the no-CpG model (T5a), which now exists.
- **Imprinted control regions** (showcase) and **allele-specific ChIP at heterozygous SNPs** (GM12878; I20).
- **External single-molecule histone data** (DiMeLo-seq, ChromSMF, Yue 2022): search before building more (T8).

## 4. Later

- **Bulk metrics:**
  - r at several resolutions (bp, 200 bp, 1 kb; I17);
  - assay-specific r given ATAC (I18);
  - report assays by difficulty.
- **Model:**
  - per-assay learned scale, then a per-assay smoothing kernel (T4 V2 / V3);
  - longer context for broad marks;
  - m6A density per fiber.
- **Bulk reference on fiber-averaged inputs (T6).**
- **Arabidopsis data.**
