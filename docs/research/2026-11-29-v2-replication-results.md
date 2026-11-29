# v2 replication results: P2-H1 and P2-H2 replicate on 456 training layouts

Status: **Tested.** Pre-registration: `2026-11-29-v2-replication-preregistration.md` (approved and committed in
41f0cb9 before any v2 label or model). Code at 10af413. Training: FarmShare Slurm job 2038157 (81 tasks, all
COMPLETED). All 80 models and the platform check saved weights, a config JSON and test predictions under `data/v2/`
(not in git).

Commands:

    .venv/bin/python -m chiptdl.v2 index && .venv/bin/python -m chiptdl.v2 build --workers 3 && .venv/bin/python -m chiptdl.v2 tasks
    sbatch scripts/v2_farmshare.sh                               # FarmShare, job 2038157
    .venv/bin/python -W ignore -m chiptdl.v2_stats --draws 2000  # data/v2/claims_B.json, data/v2/secondary_A.json

Metric: branch-current MAE (% of max |I|; negative gap = cell better) and top-10% |I| branch F1 (positive = cell
better), k = 0. Each number is the mean over 10 seeds. "bound" is the one-sided 95% cluster-bootstrap bound.
p is the exact paired sign-flip p over seeds; 1/1024 = 0.00098 is the smallest possible.

## Claims (Option B, confirmatory, fixed sequence)

All five claims were tested, since each earlier claim passed. **All five are supported**: each part has p = 0.00098,
a bound that excludes 0, and a point estimate past the minimum effect.

| # | comparison | design | metric | gap | bound | minimum effect | verdict |
|---|---|---|---|---|---|---|---|
| C1 | cell − strap_base | mac8 in-family (46 layouts) | MAE | −1.92 | −1.83 | −0.25 | supported |
| C2 | cell − node_pe | mac8 in-family | MAE | −0.237 | −0.193 | −0.15 | supported |
| | | | F1 | +0.033 | +0.025 | +0.02 | |
| C3 | cell − cell_scr | mac8 in-family | MAE | −0.187 | −0.165 | −0.15 | supported |
| | | | F1 | +0.025 | +0.019 | +0.02 | |
| C4 | cell − strap_base | ws8x8 | MAE | −2.36 | −2.26 | −0.25 | supported |
| | | ws16x16 | MAE | −1.91 | −1.87 | −0.25 | |
| C5 | cell − node_pe | cim16x4 | MAE | −0.632 | −0.523 | −0.15 | supported |
| | | | F1 | +0.112 | +0.080 | +0.02 | |
| | | ws8x8 | MAE | −0.412 | −0.382 | −0.15 | |
| | | | F1 | +0.064 | +0.057 | +0.02 | |
| | | ws16x16 | MAE | −0.372 | −0.347 | −0.15 | |
| | | | F1 | +0.064 | +0.060 | +0.02 | |

**C4 and C5 are re-tests of the same three layouts P2 tested**, now with 4.5× the training data. They are not
independent evidence about new designs.

**C3 is the narrowest pass.** On MAE the gap is −0.187 and the bound is −0.165, against a minimum effect of −0.15. On
F1 the gap is +0.025 and the bound +0.019, against +0.02. The point estimate clears the minimum effect, which is what
the rule requires; the bound is below it on F1.

## Absolute errors, Option B, k = 0 (Tested)

| design | strap_base | node | node_pe | cell_scr | cell |
|---|---|---|---|---|---|
| mac8 in-family: MAE / F1 | 2.42 / 0.754 | 0.80 / 0.889 | 0.74 / 0.895 | 0.69 / 0.902 | **0.50 / 0.927** |
| cim16x4 | 1.56 / 0.718 | 1.23 / 0.869 | 1.20 / 0.841 | 0.98 / 0.893 | **0.57 / 0.953** |
| ws8x8 | 2.84 / 0.591 | 0.92 / 0.876 | 0.89 / 0.884 | 0.81 / 0.893 | **0.48 / 0.948** |
| ws16x16 | 2.31 / 0.585 | 0.79 / 0.875 | 0.77 / 0.882 | 0.70 / 0.889 | **0.40 / 0.946** |

## Against P2 (Read from `2026-11-28-trackP2-results.md`; P2 had 5 seeds and 101 training layouts)

| cell − node_pe, MAE | P2 | v2 |
|---|---|---|
| mac8 in-family | −0.14 (11 layouts) | −0.237 (46 layouts) |
| cim16x4 | −0.52 | −0.632 |
| ws8x8 | −0.36 | −0.412 |
| ws16x16 | −0.32 | −0.372 |

With more data the face gain grew on every design rather than shrinking. Absolute cell MAE on ws16x16 fell from
0.72% to 0.40%. The prediction that would have counted against P2, that more data closes the gap, did not happen.

## Always reported, never gating (Tested)

- **Scramble share**, (cell_scr − node_pe) / (cell − node_pe): mac8 0.21, ws8x8 0.20, ws16x16 0.21, cim16x4 0.36. About
  64–80% of the face gain needs the true complex. The rest comes from extra structure that a scrambled complex also
  supplies.
- **cell − node** (MAE, mac8): −0.30 at every k.
- **Synthetic cutouts, mac8 cell − node_pe (MAE)**: k = 0 −0.237, k = 1 −0.207, k = 2 −0.178, k = 3 −0.169, k = 4 −0.110.
  The face gain falls as cutouts are added, and at k = 4 it is below the minimum effect. This repeats the Amendment 4
  finding (the gain falls as the mesh becomes irregular). cell − strap_base stays between −1.67 and −1.92.
- **Sensitivity checks.** The exact Mann-Whitney p over seeds is 5×10⁻⁶ for every claim part against a trained model (C2, C3, C5; it is not
  computed against the fixed strap_base). The stratified
  bootstrap CIs exclude 0 for every claim part.

## Option A (secondary, no claims)

Option A trains on 395 layouts and tests in-family on four families (mac8 46, ws2x2 12, ws3x3 14, ws4x4 11). k = 0:

| family | cell − strap_base, MAE | cell − node_pe, MAE | cell, MAE / F1 |
|---|---|---|---|
| mac8 | −1.89 | −0.229 | 0.53 / 0.925 |
| ws2x2 | −2.57 | −0.372 | 0.69 / 0.931 |
| ws3x3 | −2.45 | −0.525 | 0.61 / 0.934 |
| ws4x4 | −2.21 | −0.498 | 0.53 / 0.937 |

- Macro-averaged over families: cell − strap_base −2.28 (cluster CI [−2.58, −2.01]); cell − node_pe −0.406 (cluster CI
  [−0.52, −0.29]).
- Both gaps hold in every family. mac8 is the worst family for both.
- Option A node seed 0 has validation loss 0.191 against 0.075–0.083 for the other nine seeds. It is kept (no seed is
  dropped). It makes node look worse on Option A; no claim uses node.

## Platform check (reported, does not gate)

P2's `cell` seed 0 was retrained on FarmShare (Python 3.12.3, torch 2.15.0+cpu, barley-02) with P2's data and splits.

| | P2 (macOS arm64, Python 3.11) | FarmShare |
|---|---|---|
| validation loss | 0.1366 | **0.1550** (+13%) |
| P2's 5-seed range | 0.128–0.137 | |
| largest relative prediction difference against P2's saved predictions | | 0.17 |

The FarmShare run is worse than any of P2's five seeds. This is a platform difference, not a seed effect, so **v2
numbers are not interchangeable with P2 numbers trained on the laptop**. All v2 claims compare models trained on the
same platform with the same seeds, so the comparisons are not affected. The comparison with P2 above is directional
only. Not tested: which part of the stack (Python, BLAS, CPU float order) causes the difference.

## What this does not show

- No new design is held out. ws8x8, ws16x16 and cim16x4 are one layout each, re-tested.
- Labels use P2's source model (every top-layer pin at 1.8 V), which Die Studio is now checking against OpenROAD's bump
  model.
- The face gain shrinks with synthetic cutouts (above). v2 does not test real holes; the strap-removal set does that.
