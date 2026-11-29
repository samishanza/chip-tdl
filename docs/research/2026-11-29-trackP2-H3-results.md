# P2-H3 results (Amendment 3): real-macro dose response

Status: **P2-H3 killed, reversed.** The cell − node_pe advantage gets **smaller** as macros are added, not larger.
The rule needed Spearman ρ ≤ −0.8 and a 0-vs-4 interval below 0. The result is ρ = +0.8, with the 0-vs-4 interval at
+0.47 [+0.20, +0.74]. The registered kill text was "Flat"; a reversal fails the hypothesis more strongly than flat
would. Per the standing rule, work stopped here for the user's decision.

All numbers are **Tested**. Commands (choices logged 2026-11-29, before any result):

    .venv/bin/python -m chiptdl.pdn_macro build     # data/macro_index.json, data/macro_pdn_index.json, complexes, bases
    sh data/p2_macro_queue.sh                       # pdn_macro train; pdn_macro stats --draws 1000
    # outputs: data/results_p2_macro.json, data/ci_p2_macro.json, logs data/p2_macro_train.log, data/p2_macro_stats.log

## Data (set (b), Die Studio)

The set has 12 runs, `dr_k{m}_p{p}`: m = 0, 1, 2, 4 copies of the cim16x4 macro (byte-identical LEF) at 3 placements
each (Slurm 2036462, die-studio commit da91e23, `runs/farmshare/macro-dose/HANDOFF.md`). The macro is an estimate
(abstract LEF and estimated Liberty).

- **Label check.** The exact solve's worst drop is within −3.5% to +13% of OpenROAD PSM on every run. The KCL
  residual is ≤ 1.4e-16.
- **Drop size.** Worst drops are 63–205 µV. Every metric is relative, so the small absolute scale does not matter.
- **Holes do not track macro count.** The b1 of the filled complex is 0 for every m = 0 run. For m = 1 it is 1, 0, 1;
  for m = 2 it is 4, 0, 0; for m = 4 it is 3, 16, 9. Some placements put the macro where the grid stays intact.
- **The three m = 0 runs are identical**, as Die Studio reported.

## Models: retrained, reproduced exactly

P2's weights were not saved, so `cell` and `node_pe` were retrained with the identical P2 config (5 seeds). Every
retrained seed matches its P2 validation loss to 4 decimals. Its predictions on the saved P2 test items are
bit-identical: the maximum relative difference is 0. These are the same models evaluated in the P2 results.

## P2-H3 (primary: branch-current MAE, % of max |I|; units = layouts, 3 per macro count)

| macros m | cell | node_pe | strap_base | cell − node_pe |
|---|---|---|---|---|
| 0 | 0.94 [0.88, 1.00] | 1.77 [1.63, 1.93] | 2.17 | −0.83 [−1.01, −0.66] |
| 1 | 0.64 [0.45, 0.83] | 1.07 [0.76, 1.36] | 1.45 | −0.43 [−0.58, −0.29] |
| 2 | 0.97 [0.71, 1.30] | 1.54 [1.20, 1.94] | 2.19 | −0.57 [−0.75, −0.41] |
| 4 | 0.93 [0.63, 1.20] | 1.28 [0.82, 1.68] | 2.02 | −0.35 [−0.55, −0.18] |

- **The gap across m.** The gap by m is −0.83, −0.43, −0.57, −0.35, so ρ = +0.8. The m4 − m0 difference is
  +0.47 [+0.20, +0.74], which excludes 0 on the wrong side.
- **The other metrics agree.** Current F1 gap by m: +0.072, +0.051, +0.049, +0.050 (ρ = −0.8 for a higher-is-better
  metric, which means the gain falls). m4 − m0: −0.023 [−0.043, −0.003].
- **The block sensitivity analysis gives the same call.** With 20 µm blocks (2,187 per count), the current-MAE
  m4 − m0 is +0.47 [+0.25, +0.70].
- **Caveat.** The m = 0 interval carries seed variance only, because its three runs are identical.

**Exploratory, not a test.** Against each layout's real hole count instead of macro count, the per-layout gap (mean
of 5 seeds) also shrinks as holes increase: Spearman ρ = +0.55 over 12 layouts, p = 0.06. The layout with the most
holes (dr_k4_p1, b1 = 16) has the smallest gap, −0.21. The reversal holds whether "dose" means macros or holes.

## What still holds

- cell + residual beats node_pe + residual at **every** macro count, on both current MAE and F1, with intervals
  excluding 0. This is consistent with P2-H2.
- cell + residual beats the strap-level solve alone by about 2× at every macro count.

## What this means

Faces help the residual on every design tested. But they help **most** on a grid with no holes, and less as macros
cut holes into it. The round-3 story that faces matter because of real holes is not supported. Two readings fit
the data, and this set cannot tell them apart:

1. On these small grids the face gain is about regular mesh structure (cycles the face operator smooths over), and
   macros break up that structure.
2. Macro regions are where the strap-level base is already less wrong, which leaves less residual for any model to
   fix.

Telling them apart would need a new amendment, for example face gain per region (inside vs outside macro shadows).
