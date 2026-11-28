# Track P results (Amendment 2): Hodge-PDN on SKY130 static IR drop

Status: **P-H2 killed, P-H3 killed, P-H1 kill condition fires on 2 of 3 held-out designs** (supported on cim16x4
only). Per the standing rule, work stopped here for the user's decision.

All numbers **Tested**. Commands:

    sh data/p_queue.sh                                   # train --epochs 40 --seeds 5, then pcg
    .venv/bin/python -W ignore -m chiptdl.pdn_stats --draws 1000   # data/ci_p_main.json, log data/p_stats.log

Tuning (seed 0, mac8 validation, k = 0, 2, 4) picked L = 8 for every model; lr 1e-3 for node and node_pe, 2e-3 for
cell and cell_scr. Parameters: node 386,081, node_pe 387,841, cell and cell_scr 386,241.
Five seeds each; mean validation loss node 0.619, node_pe 0.550, cell 0.479, cell_scr 0.500.

## P-H1 (real PDNs, k = 0; held-out designs)

Gaps are cell − B, with 95% paired hierarchical bootstrap intervals (seeds, then 20 µm blocks). Current MAE is a % of
max |I| (negative = cell better). F1 is the top-10% |I| branch F1 (positive = cell better).

| design (units) | vs node_pe: current MAE | vs node_pe: F1 | vs cell_scr: current MAE | vs cell_scr: F1 |
|---|---|---|---|---|
| cim16x4 (144 blocks) | −0.31 [−0.47, −0.15] | +0.083 [+0.031, +0.148] | −0.31 [−0.51, −0.12] | +0.049 [+0.014, +0.092] |
| ws8x8 (1,680) | −66.2 [−70.6, −60.8] | +0.133 [+0.105, +0.158] | **+5.15 [+3.93, +6.37]** | +0.048 [+0.033, +0.063] |
| ws16x16 (6,972) | −201 [−218, −181] | +0.105 [+0.073, +0.133] | **+13.2 [+9.4, +17.3]** | +0.047 [+0.025, +0.069] |
| mac8 in-family (11 layouts, not held out) | −0.17 [−0.50, +0.17] tie | +0.013 tie | tie | tie |

- **cim16x4**, the only held-out design with real holes (b1 = 4 from its macro): every part of the rule holds. Cell
  beats node_pe on both metrics, and the scramble loses the gain.
- **ws8x8 and ws16x16**: cell beats node_pe only because node_pe collapses (current MAE 84% and 254%). The scrambled
  complex has **lower** current MAE than the true one, so the scramble keeps the gain. That is the kill condition.
  The F1 part survives the scramble on both.
- **The trivial baseline beats every model on the ws arrays.** Predicting zero drop gives current MAE 3.3% (ws8x8)
  and 2.6% (ws16x16); the best model gets 12.3% and 39.5%. On mac8 (zero: 4.3%) and cim16x4 (zero: 3.1%), all models
  beat it. The models do not extrapolate from the ~1k-node training layouts to grids 60–250× larger. That is a scale
  failure, not a topology result.

## P-H2 (synthetic cutouts, k = 0–4): killed

The rule needs the cell − node_pe current-MAE gap to fall with k: Spearman ρ ≤ −0.8 and a k4 − k0 difference < 0.

| set | gap by k = 0..4 | ρ | k4 − k0 [95%] |
|---|---|---|---|
| mac8 | −0.17, −0.08, −0.03, −0.08, −0.08 | +0.2 | +0.09 [−0.35, +0.53] |
| cim16x4 | −0.31, −0.28, −0.34, −0.58, −0.31 | −0.6 | −0.00 [−0.26, +0.22] |
| ws8x8 | −66.2, −5.7, +10.4, +8.7, +10.3 | +0.7 | +76.5 [+71.0, +80.8] |
| ws16x16 | −201, +22.0, +31.5, +26.3, +33.6 | +0.9 | +235 [+214, +252] |

- No set meets the rule. On the ws arrays the gap moves the wrong way, because node_pe recovers once cutouts exist.
- The F1 gap does not grow with holes either: ρ is −0.1, +0.2, −0.9 and 0.0.

## P-H3 (learning vs the solver, ws16x16, 248,886 free nodes): killed (as predicted at registration)

| method | time | drop MAE (% of max drop) |
|---|---|---|
| exact sparse solve (spsolve) | 0.24 s | 0 |
| PCG, Jacobi preconditioner, to 1e-8 | 0.59 s, 279 iterations | 2e-8 |
| PCG, ILU preconditioner, to 1e-8 | 0.25 s including 0.22 s setup, 3 iterations | 1e-9 |
| zero initial guess | 0 | 3.3 |
| node model inference | 3.0 s (median of 5 seeds) | 132 |
| cell model inference | 3.9 s | 63 |

- **Matched time:** model inference is 12–16× slower than the exact solve, and its error is worse than PCG's starting
  point.
- **Warm start:** Jacobi needs 316–349 iterations from a model's prediction, against 279 from zero. That is a 13–25%
  **increase**. ILU needs 4 iterations from any model's prediction against 3 from zero. Neither reaches the 30% saving.

## What survives

- On the one held-out design with real holes (cim16x4), faces help and the scramble removes the help. That is
  consistent with the hypothesis but rests on one design (n = 144 blocks). Not a general finding.
- The F1 (EM-proxy ranking) advantage of the true complex over the scramble holds on all three held-out designs. It is
  a secondary metric; the rule needs both metrics.

## Not tested

- Why node_pe collapses at k = 0 on the ws arrays and recovers at k ≥ 1. Suspect: the positional-encoding scale
  (shortest-path resistance, RWSE) falls outside its training range.
- Training on larger grids, multigrid or long-range architectures, and real-macro designs from die-studio (not
  requested).
