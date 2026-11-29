# Amendment 4 (exploratory): why the face gain shrinks with macros, and a warm-start check

Status: **exploratory**. Nothing here supports or kills a hypothesis. The choices were logged in the pre-registration
before any number was computed (2026-11-29 entry). No model was retrained. The data are the 12 Die Studio macro runs
and the saved P2-H3 predictions (`cell` and `node_pe`, 5 seeds each).

All numbers are **Tested**. Commands:

    .venv/bin/python -m chiptdl.pdn_explore regions   # E1, E2 -> data/explore_a4.json (log data/explore_a4.log)
    .venv/bin/python -m chiptdl.pdn_explore warm      # E3     -> data/explore_a4_warm.json (log data/explore_a4_warm.log)

**Sign convention.** Here **gain** = node_pe error − cell error, so **positive means faces help**. This is the
opposite sign of the "gap" in the P2-H3 note. Errors are branch-current MAE as % of the layout's max |I|. Intervals
are 95% bootstraps over layouts, then seeds (1,000 draws). At m = 0 the 9 macro layouts' footprints are laid over
the m = 0 layout ("would-be" regions); its three runs are identical. Sanity check: the m = 0 far-region numbers
(cell 0.95, node_pe 1.77) match the P2-H3 m = 0 row.

## In one paragraph

Neither reading explains the reversal on its own. **R2** ("the base is already less wrong near macros") holds only
strictly inside a footprint. There the base is nearly exact, but that is at most 2% of branches. In the 10 µm ring
around a macro the base is as wrong as anywhere else, yet the face gain falls to about zero. **R1** ("faces need a
regular mesh") fits better. The gain falls with local face-size irregularity, and this happens **at m = 0 too**,
where base error does not track irregularity. But the gain also halves far from any macro (0.83 → 0.33 at m = 4),
which local regularity cannot explain. The data suggest a third reading, **R3: distribution shift**. No training
layout contains a macro, and inside footprints both models are 13–45× worse than the base they correct.

## E1: error by region (current MAE, % of max |I|)

| m | region | base | cell | node_pe | gain (faces help if > 0) |
|---|---|---|---|---|---|
| 0 | would-be inside | 2.02 | 0.88 | 1.76 | +0.88 [+0.67, +1.10] |
| 0 | would-be ring | 1.66 | 0.87 | 1.59 | +0.72 [+0.48, +1.00] |
| 0 | far | 2.15 | 0.95 | 1.77 | +0.83 [+0.64, +1.01] |
| 1 | inside (285 branches) | 0.20 | 2.58 | 4.33 | +1.74 [−0.51, +4.18] |
| 1 | ring (1,541) | 1.93 | 1.01 | 1.15 | +0.14 [−0.02, +0.32] |
| 1 | far (66,558) | 1.44 | 0.63 | 1.05 | +0.43 [+0.29, +0.58] |
| 2 | inside (565) | 0.22 | 3.72 | 6.20 | +2.48 [−1.01, +5.97] |
| 2 | ring (2,626) | 1.83 | 1.25 | 1.28 | +0.03 [−0.15, +0.22] |
| 2 | far (61,992) | 2.22 | 0.93 | 1.50 | +0.58 [+0.45, +0.72] |
| 4 | inside (1,125) | 0.13 | 2.98 | 5.88 | +2.89 [−0.14, +5.76] |
| 4 | ring (5,822) | 1.44 | 1.03 | 1.07 | +0.04 [−0.13, +0.20] |
| 4 | far (52,623) | 2.10 | 0.87 | 1.20 | +0.33 [+0.18, +0.48] |

- **Inside footprints the base is nearly exact.** Its current error is 0.13–0.22%, and its drop error is 0.0002%
  against 1.0–1.6% elsewhere. Only met4/met5 straps run over the macro, and the strap-level solve keeps them
  exactly. Both models add error there. cell is 2.6–3.7% and node_pe is 4.3–6.2%, against the base's 0.13–0.22%.
- **The ring loses the face gain at the same base error.** The ring gain is +0.03 to +0.14 with intervals
  including 0. At m = 0, the same would-be ring gains +0.72. Base error in the ring (1.4–1.9%) is no lower than far
  away (1.4–2.2%). So R2 does not explain the ring.
- **The far region also loses about half its gain**: +0.83 (m = 0), +0.43, +0.58, +0.33 (m = 4). Its base error is
  unchanged at m = 4 (2.10 vs 2.15). The relative gain (gain / base error) falls from 0.38 to 0.16. This is a
  layout-wide effect, not a local one.

## E2: gain vs local mesh regularity (radius 10 µm around each branch)

**Distance to the nearest unfilled face**, macro layouts:

| distance | branches | gain |
|---|---|---|
| < 10 µm | 222 | +0.09 [−0.21, +0.38] |
| 10–20 µm | 1,336 | +0.69 [+0.39, +1.03] |
| 20–40 µm | 3,120 | +0.54 [+0.22, +0.89] |
| ≥ 40 µm | 122,339 | +0.44 [+0.28, +0.64] |
| layout has no hole | 66,120 | +0.46 [+0.30, +0.63] |

- The gain vanishes only right next to a hole, and that is 222 branches. Beyond 10 µm it is not monotone in distance.
  The pooled Spearman ρ is +0.08.
- "Share of nearby faces filled < 1" selects the same 222 branches, so measure (a) adds nothing beyond (b).

**Face-size irregularity** is the coefficient of variation of the areas of faces nearby. It is defined only where at
least 2 face centroids lie within 10 µm: 26% of branches. Quartile edges are pooled over the 12 layouts; the
first edge is about 0, so Q1 means perfectly uniform faces.

| | Q1 (uniform) | Q2 (< 0.25) | Q3 (0.25–0.31) | Q4 (≥ 0.31) | Spearman ρ |
|---|---|---|---|---|---|
| macro layouts, gain | +0.37 [+0.24, +0.50] | +0.34 | +0.24 | +0.22 [+0.14, +0.30] | −0.06 |
| m = 0, gain | +1.23 [+1.03, +1.38] | +0.92 | +0.39 | +0.24 [+0.16, +0.31] | −0.23 (8,501 branches) |
| m = 0, base error | 1.14 | 3.55 | 4.83 | 2.75 | |

At m = 0 the gain falls fivefold from uniform to irregular faces, while base error does not follow the same order.
This is the clearest evidence for R1, and it does not need a macro. It is exploratory and comes from one layout, so
the interval reflects seed variation only.

The gain by base-error decile (near vs far) is inconclusive. Base errors tie heavily in the low deciles, so those
bins are degenerate. See `by_base_decile|macro` in the JSON.

## What the exploratory data point to

1. **R2 (base already right) is not the main cause.** It is true only inside footprints, which is ≤ 2% of branches.
   The ring and far regions lose gain at unchanged base error.
2. **R1 (regular mesh) is part of it.** The gain falls with face-size irregularity, at m = 0 as well, and it is
   lost within about 10 µm of macros and holes.
3. **R3 (distribution shift) is a new candidate, not pre-registered.** P2 trained on no macro layout: cim16x4 is
   held out, and no other training design has a macro. Both models do far worse than the base inside footprints, and
   the gain also falls far from any macro. Both point to inputs unlike training rather than to topology.
4. **A practical point.** Where the base is exact (inside footprints), the learned residual only adds error. Gating
   the residual to 0 there is an obvious fix to test later. It is not tested here.

## E3: warm-starting the exact solve (12 macro runs, 17–21k free nodes)

PCG to ‖r‖ ≤ 1e-8 ‖b‖ (Track P's `pcg`). Times are CG only, median of 3 repeats. The final max relative error
against `spsolve` is ≤ 3.1e-8 for every start.

| start | Jacobi iterations (median, range) | vs zero | Jacobi CG time (median) | ILU iterations |
|---|---|---|---|---|
| zero | 266 (204–302) | — | 0.038 s | 3 |
| strap_base | 252 (192–293) | −2% to −8% on all 12 | 0.036 s | 3 |
| cell (median of 5 seeds) | 242 (226–282) | −6% to −11% on the 9 macro runs; **+11% on m = 0** | 0.035 s | 3 |

- **Initial relative residual:** zero 1.0; strap_base 3.1–5.1 (larger than starting from zero, yet fewer
  iterations); cell 0.40–0.48. **Initial drop error:** strap_base 0.6–1.9%, cell 0.3–1.0%.
- **Reference times:** `spsolve` 0.011–0.017 s (median 0.015 s). ILU setup about 0.015 s. Building the strap_base
  start 0.013–0.019 s, as long as the exact solve itself. The cell forward pass is **Not tested**, because the
  retrained weights were not saved.
- **Reading.** A warm start trims at most about 11% of Jacobi iterations, and the face-corrected start is worse than
  zero on the regular m = 0 grid. With ILU, every start converges in 3 iterations. At this size the direct solve
  is faster than any CG path. As in Track P, **there is no speed case**.

## Proposed, not run: a strap-removal dose experiment (Die Studio, for a later confirmatory test)

The goal is to make holes without macros, so that R1 and R2 predict opposite signs. R3 is controlled separately.

- **Bases.** Two layouts with no macro: the macro-dose m = 0 layout (`dr_k0`) and one ws4x4 layout. Each gives a second
  family.
- **Dose.** Remove s ∈ {0, 1, 2, 4} met4 straps (whole strap segments between two met5 crossings) inside the core, at 3
  seeded locations per dose. That is 12 runs per base, 24 in all. Removal must leave no floating component; Die Studio
  checks this.
- **How.** Placement and routing are held fixed: edit SPECIALNETS in `6_final`, then rerun `analyze_power_grid` and
  `die_extract`. Cell currents and positions are then identical by construction, and only the grid changes. A check
  re-flows 3 of the runs from floorplan with a modified PDN script, to show the label barely moves.
- **Cost.** PSM and die_extract only, no re-route, on FarmShare: about 24 short jobs. Die Studio's minutes; ask first.
- **Complex.** Under the current rule, a gap left by a removed strap becomes a larger *filled* face (no macro OBS), so b1
  does not change. The confirmatory amendment should therefore pre-register two complexes: (i) the current rule,
  which tests irregularity; (ii) a "gap rule", where a face is unfilled when its area exceeds 2× the layout's median
  face area, which tests holes.
- **Opposite predictions.**
  - R1 says the face gain (node_pe − cell) falls with s.
  - R2 says it rises. Removing a strap also removes via landings, so met1 current lumps farther away, the base gets
    worse, and there is more residual to correct.
  - E1 measures the base error per dose directly, so whether R2's premise holds is checked, not assumed.
- **R3 control.** A second arm adds the strap-removed layouts of one base to training (frozen P2 config) and tests on
  the other base. If the gain recovers when such layouts are seen in training, the fall was distribution shift, not
  topology.
- **Decision rule, to fix in the confirmatory amendment.** P2-H3's form: Spearman over s ≤ −0.8 with the s4 − s0
  interval excluding 0, per base. Under the v2 statistics (10 seeds, fixed claim order), see the v2 draft.
