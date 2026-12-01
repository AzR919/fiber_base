# Done, December 2026

What was finished, newest first: a new item goes on top. One file per month (`TODONE_YY_MM.md`). Each item says
what was done, the result in a line, and where the details are. Open work stays in `TODO.md`. November:
`TODONE_26_11.md`.

## 1 Dec

- **R1a+F-S on the sealed pair (added after scoring):** trained on nibi `2026-11-29_04`–`06` (3 seeds, 15 epochs),
  scored `2026-11-30_00`–`11`, analysis rerun over every model (`_12`). Both dev predictions held: equal to R1a-S on
  bulk (|Δ| ≤ 0.012, nothing clear), CTCF footprint slightly weaker (+0.90 / +0.94 vs +1.05 / +1.08, every seed
  passes); passes every biology test (XI 15 of 15 directions). Primary endpoints unchanged. The ladder holds on the
  sealed pair: Rules < MLP < network = network + features. `Nov_29_sealed.md` §10, `Nov_30.md` (bulk table).
