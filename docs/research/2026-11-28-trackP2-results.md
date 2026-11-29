# Track P2 results (Amendment 3): learned residual on a strap-level solve

Status: **P2-H1 supported. P2-H2 supported** on all three held-out designs at k = 0, with the caveats below.
**P2-H3 pending**: the real-macro designs have been requested from Die Studio and have not arrived.

All numbers are **Tested**. Commands:

    .venv/bin/python -m chiptdl.pdn_base                                       # data/pdn_base/, 550 bases, 0 orphans
    sh data/p2_queue.sh      # pdn_train train --track p2 --epochs 40 --seeds 5; pdn_stats --track p2 --draws 1000
    # outputs: data/results_p2_main.json, data/ci_p2_main.json, logs data/p2_train.log, data/p2_stats.log

Tuning (seed 0, mac8 validation) picked lr 2e-3 and L = 8 for all four models (data/p2_tuning.json). Parameters:
node 386,401, node_pe 388,161, cell and cell_scr 386,497. Five seeds each. Mean validation loss: node 0.185,
node_pe 0.142, cell 0.133, cell_scr 0.157. The strap base alone scores 2.83.

Intervals are 95% paired hierarchical bootstraps over 1,000 draws (seeds, then 20 µm blocks; layouts for mac8).
Current MAE is a % of max |I| (negative gap = A better). F1 is the top-10% |I| branch F1 (positive = A better).

## P2-H1: does the residual beat the physics base and zero at scale? (primary: current MAE, k = 0)

| design (blocks) | cell − strap_base | node − strap_base | cell − zero | node − zero |
|---|---|---|---|---|
| ws8x8 (1,680) | −2.00 [−2.13, −1.87] | −1.69 [−1.81, −1.58] | −2.46 [−2.58, −2.32] | −2.15 [−2.27, −2.03] |
| ws16x16 (6,972) | −1.59 [−1.65, −1.53] | −1.33 [−1.37, −1.28] | −1.93 [−1.99, −1.87] | −1.66 [−1.71, −1.62] |

The rule needed cell or node + residual to beat both baselines on both ws arrays, with the interval excluding 0.
Both models do, on every k (0–4) as well. **Supported.**

Absolute current MAE on ws16x16 at k = 0: cell 0.72%, node 0.99%, strap_base 2.31%, zero 2.65%. In Track P every
model was worse than zero on the ws arrays. The residual formulation reverses that.

On cim16x4 (not part of the rule), cell beats strap_base (−0.55 [−0.93, −0.16]) and node ties it
(−0.25 [−0.59, +0.13]).

## P2-H2: do faces help the residual? (the P-H1 rule, k = 0, as in Track P)

| design | cell − node_pe: current MAE | cell − node_pe: F1 | cell − cell_scr: current MAE | cell − cell_scr: F1 |
|---|---|---|---|---|
| cim16x4 (144) | −0.52 [−0.76, −0.27] | +0.069 [+0.032, +0.113] | −0.35 [−0.52, −0.16] | +0.064 [+0.028, +0.105] |
| ws8x8 (1,680) | −0.36 [−0.45, −0.26] | +0.058 [+0.041, +0.074] | −0.19 [−0.24, −0.14] | +0.046 [+0.037, +0.056] |
| ws16x16 (6,972) | −0.32 [−0.40, −0.24] | +0.058 [+0.041, +0.072] | −0.17 [−0.21, −0.14] | +0.047 [+0.038, +0.057] |
| mac8 in-family (11 layouts, not held out) | −0.14 [−0.23, −0.06] | +0.041 [+0.022, +0.059] | −0.11 [−0.15, −0.07] | +0.032 [+0.016, +0.047] |

cell beats node_pe on both metrics on every held-out design. The true complex also beats its degree-preserving
scramble on both metrics on every held-out design, which is how Track P read "the scramble loses the gain".
**Supported.**

The same pattern holds at k = 1–4, with one exception: cim16x4 at k = 4, where cell − cell_scr F1 ties
(+0.020 [−0.025, +0.061]). The rule is read at k = 0, so this does not change the call.

## Caveats (read these with the calls)

- **Part of the gain survives the scramble.** On current MAE, cell_scr still beats node_pe: 0.89% vs 1.04% on ws16x16,
  1.04% vs 1.21% on ws8x8, and 1.35% vs 1.52% on cim16x4. The share of the cell − node_pe gain that needs the true faces
  is 54% on ws16x16, 53% on ws8x8 and 67% on cim16x4. The rest comes from the cell architecture itself, not from the
  correct topology. The pre-registered rule is met, but "faces help" is about half the story.
- **One layout per held-out design.** The bootstrap resamples seeds and 20 µm blocks within a single layout, so the
  intervals do not cover layout-to-layout variation within a design.
- **The ws arrays were seen in Track P** (disclosed in Amendment 3). strap_base was designed after the Track P
  failure on them. No P2 model or tuning choice used them, but this is not a fresh test set. P2-H3 on the
  real-macro designs is the clean one.
- node_pe does not beat node on the ws arrays (ties), and loses to node on cim16x4 (+0.21 [+0.03, +0.43]). The
  positional encodings do not help the residual.

## Reported, not a hypothesis: time on ws16x16 (248,886 free nodes)

| step | wall time |
|---|---|
| exact sparse solve (Track P) | 0.24 s |
| strap_base (lumping + reduced solve, 156,526 nodes) | 0.16 s (solve alone 0.07 s) |
| residual forward pass, median of 5 seeds | cell 1.75 s, node 2.36 s, node_pe 2.62 s, cell_scr 2.87 s |

Base + residual takes about 1.9–3.0 s, against 0.24 s for the exact answer. **There is no speed case.** The finding is
about accuracy from a cheap physics base plus a learned correction. Producing the answer faster than the solver is a
separate question.

## What this means

The one round-3 result that holds up is this: a learned residual on a strap-level solve gives held-out branch
currents about 3× more accurate than the base and 3.7× more accurate than zero. On that residual, the true
face complex beats both a capacity-matched node model and its own scramble on every held-out design. This is the
TopoDeep lesson again: physics base plus residual works where pure learning did not. About half the face gain is
architectural rather than topological.
