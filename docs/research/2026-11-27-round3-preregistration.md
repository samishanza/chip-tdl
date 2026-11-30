# Round 3 pre-registration: does any target here have a higher-order cause the baseline cannot be given?

**Status:** APPROVED by the user 2026-11-27 (Track A first). Committed before any round-3 run.
Later changes go under *Amendments*, dated; nothing above them is edited after approval.

## Framing

Round 3 is a **falsification campaign**, not an architecture search. The question is not "is TDL better than a
GNN" but whether a target has a higher-order cause that a hypergraph cannot simply be handed as a feature. Two
inputs shape it:

- **Phase 0 audit** ([meta table](2026-11-27-four-ties-meta.md)): across the three projects, the higher level beat its
  matched ablation only on meshed power grids, where the complex has cycles (b₁ > 0) and the target (line flow) lives
  partly in the cycle space. It tied or lost on the sphere (TopoFlow), the radial feeder and chip-tdl's filled
  lattices, all with b₁ = 0. With 5 seeds and intervals, chip-tdl's "ties" are mostly small significant losses on the
  unseen arrays, plus two wins on coupling capacitance when RUDY is hidden.
- **The user's literature note (2026-11-27)** — cited claims, not independently read here: ties against well-tuned
  graph/hypergraph baselines with structural encodings are the field's usual outcome (TopoBench; arXiv 2610.07981,
  2502.09570, 2505.15405 HOPSE, 2605.07397); higher-order wins concentrate where the target is defined by higher
  cells, where the signal is an oriented flow around real holes (SCoNe, 2102.10058), or under distribution shift a
  built-in bias handles; regular grid complexes are a proven message-passing blind spot (Topological Blindspots, ICLR
  2025); and five implementation choices can collapse a TNN to its hypergraph (readout, separate up/down operators,
  per-rank normalisation, feature lifting, evaluation fairness). Before any of these is cited in a write-up, the paper
  is read and the claim checked (Rule: don't invent results).

Two tracks, in order. **Track B runs only if Track A leaves a live hypothesis**, or with the user's explicit go-ahead.

## Track A — falsification on the existing SKY130 data (≈ 1 week, laptop only)

### A1. Protocol hardening (prerequisite)
Fixed hash-threshold splits by design family / setting (stable when runs are added); WL-hash deduplication of
layouts; 5–10 seeds; equal tuning budget per model (same epochs, grid of 6 learning-rate × width points, selection on
validation only); parameter counts within ±3%; paired hierarchical bootstrap over seeds and held-out layouts. A test
fails on family overlap or duplicate layouts across splits.

### A2. Implementation audit
Per-rank LayerNorm; symmetric per-neighbourhood normalisation with log-degree features kept; separate up / down
operators (already separate) and an explicit net ← tile ← voxel readout path; gradient-norm and message-share logging
per rank; depth sweep 1–8. Native higher-cell features (per-layer track supply from the tech LEF, power-grid and macro
blockage read from DEF + Die Studio's abstract macro LEFs, pin-access density, absolute tile coordinates as
cover-breaking features) versus features lifted from nets.

### A3. Matched-information baselines and structure controls
For the round 1–2 targets (per-net length / R / total C / coupling C; per-net layer split; vias):
hypergraph + pooled native tile/voxel features; hypergraph + HOPSE-style random-walk / Laplacian encodings of the
Hasse graph; clique-expansion GCN/GIN + structural encodings; gradient-boosted trees on hand features; a no-lift
model; **degree-preserving scrambles** of the net–tile and voxel incidences (same counts, wrong places); and a
residual test (trees on the hypergraph's residuals using tile/voxel features: does ΔR² exceed 0?).

### A4. Positive and negative controls on the real complexes
Synthetic targets computed on the real layouts: (i) a target defined by the tile level — e.g. per net, the number of
other nets sharing ≥ 2 of its tiles on the same layer, weighted by track supply; (ii) a target needing an oriented
flow around a cycle (a synthetic circulation on a lattice with an inserted hole); (iii) a feature-only negative
control (a function of each net's own pins). Aggregate features hidden.

### A5. Betti audit and stratified errors
b₀, b₁ of every complex with macros as holes (done for the current complexes: all b₁ = 0, and cim16x4's macros are
not yet visible); error broken down by net length, fanout, local demand / capacity, distance to macros.

### Track A hypotheses

Δ = metric(TDL) − metric(best matched-information baseline), paired; negative favours TDL. A tie is an interval
containing 0.

| ID | Hypothesis | Supported if | Killed if |
|---|---|---|---|
| A-H1 | The implementation can use higher-order signal | Positive controls (i) and (ii): Δ < 0, interval excludes 0, relative improvement ≥ 20%; negative control (iii): tie | Tie on (i) or (ii) after the A2 fixes: report; no Track B architecture work without the user |
| A-H2 | The tile/voxel levels carry information the hypergraph cannot be given | On any real target, TDL beats the best matched-information baseline (A3) with the interval excluding 0, and the degree-preserving scramble removes the gain | Matched-information baselines tie or beat TDL on every real target, or the scramble keeps the gain |
| A-H3 | Coupling capacitance is the exception | The coupling win with RUDY hidden survives A1–A3 (vs hypergraph + native tile features) | It disappears against hypergraph + native features |
| A-H4 | Any remaining gain sits where interaction is strong | Δ is more negative for nets in the top quintile of local demand / capacity than in the bottom (difference interval < 0) | Same Δ across quintiles |

## Track B — where theory says higher order should matter (only if Track A leaves a live hypothesis)

| ID | Experiment | Supported if | Killed if |
|---|---|---|---|
| B-H1 | **Macros as holes**: routing complex with macros as unfilled cells (b₁ > 0); predict which side of a macro each straddling net routes around, and its detour ratio; SCoNe-style oriented edge model (odd nonlinearity) vs hypergraph + explicit straddle features; mirrored layouts as the equivariance test | TDL better in-distribution or under mirroring, interval excluding 0 | Tie on both |
| B-H2 | **Pairwise coupling**: net-pair coupling from SPEF (sparse top-k with explicit zeros); layer- and direction-conditioned sheaf vs hypergraph + pair features | Sheaf better, interval excluding 0 | Tie |
| B-H3 | **Congestion dial**: the gap vs routing competition (utilisation, max routing layer) on a multi-PDK dataset | Spearman ρ(bin, Δ) ≤ −0.8 and top-vs-bottom-bin difference < 0 | Flat |
| B-H4 | **Scale**: met3+ under-prediction on large held-out designs falls with training-set size | Monotone, and 50% → 100% improves | Plateau with bias > 15% |
| B-H5 | **Cross-domain**: one cycle-structure measure (b₁ of the acted-on complex and the share of target variance in the cycle space, e.g. TopoDeep's loop-flow share) orders the ~13 matched ablations | Spearman ρ ≥ 0.6, permutation p < 0.05 | ρ < 0.3 |

Track B data plan (unchanged from the first draft): ORFS in Die Studio's pinned image
(`openroad/orfs@sha256:b7be8a1b…905510`) on SKY130HD / Nangate45 / ASAP7 (GF180 if it runs), bundled designs (gcd,
aes, ibex, jpeg, riscv32i; larger ones once stable) plus Die Studio's generators; sweeps over utilisation, aspect ratio,
max routing layer and density; labels per net / layer / pair, detour, DRVs, OpenSTA slacks; ≥ 1,000 routed runs over
≥ 10 families as the target, with the count reached reported. CircuitNet only if licence and labels fit.

**Larger designs from Die Studio** (the user's request): Die Studio's systolic-array search space already produces
ws2x2–ws16x16 at varied clock, utilisation and density (commits 6789534, 566e767, in another session). Track A uses
whatever runs exist; for B-H4, larger arrays (ws12x12, ws16x16, ws24x24 at several utilisations) and CIM designs with
real macro LEFs are requested through Die Studio's own flow, not edited from here.

## Metrics, statistics, reporting

Per-net MAPE (floors: 1 µm, 0.1 fF, 0.05 fF, 1 Ω), layer-split error (half L1 of layer shares), upper-layer F1,
design-total error per layer, via MAPE; for pairs, coupling MAPE on true pairs and recall@k; detour ratio MAE. All with
5+ seeds and 95% paired hierarchical bootstrap intervals over held-out designs (net-level intervals labelled as such).
Every model reports parameters, wall time and FLOPs including lifting cost.

## Compute (decision for the user)

Track A: laptop only (minutes per run; ~24 GB free is enough). Track B: Die Studio's GitHub runs have used ~1,100 Actions
minutes this month; 1,000 runs need roughly 10,000–30,000 runner-minutes. Options: (a) Actions on a private repo
(paid beyond the free quota); (b) a public runner repo holding only ORFS configs (free standard runners; makes those
configs public); (c) a Stanford cluster account; (d) a reduced sweep inside the free quota. Local Docker is not
installed; safe cache clean-up would free only ~5 GB (most of the disk is /Applications, system data and swap).

## Amendments

- 2026-11-27: the user upgraded to GitHub Pro (3,000 Actions minutes a month). Track B flow runs use Actions within that quota; anything beyond it is asked first.
- 2026-11-27: **A-H1 killed** as pre-registered (`2026-11-27-trackA-controls.md`). Track A's real-target runs
  (A-H2–A-H4) continue unchanged.
- 2026-11-27 — **Amendment 2 (APPROVED by the user 2026-11-27): Track
  B is replaced by Track P, the power-delivery network.** B-H1–B-H5 move to "deferred". Reason: the A-H1 kill plus
  the user's literature note. Per-net targets have no higher-order cause a matched baseline cannot be given. The PDN
  is a resistor network whose physics sits on branches (currents, KCL), faces (KVL) and holes (macro cutouts). The
  label pipeline was built before the vote, because it is data, not a model (`2026-11-27-pdn-labels.md`): 110
  runs, worst-case drop within a median 1.3% of OpenROAD PSM, tile-map r = 0.989.

  **Degeneracy, stated up front.** With known conductances and currents, KCL + KVL + Ohm determine the solution
  uniquely. A hard KCL + KVL projection is therefore the exact solve, and "GNN + the same projection" equals the
  label. So no model gets a hard projection. Every model uses the same output parameterisation: it predicts node
  drops; branch currents follow from Ohm, so KVL is exact; and KCL is a soft residual loss ‖G d − i‖ with the same
  weight for all models. Learning is only worth anything against the solver at matched time, which P-H3 tests.

  **Complex (fixed now).** 0-cells: PDN nodes. 1-cells: wire pieces and via cuts, oriented by node index, with
  conductance, layer, length and width. 2-cells: every minimal planar face of each layer's grid (rails × straps,
  found as the bounded faces of the planar embedding per layer), plus via quads (two vias and the two wire pieces
  between them on adjacent layers). Faces whose interior lies in a hard-macro footprint on any layer where that macro
  has OBS are **not** filled, so cim16x4's cutout stays a hole on met1–met3. b1 of the filled complex is reported for
  every run before training.

  **Inputs.** Per node: layer, coordinates, injected current, source flag, local current density. Per branch:
  conductance, layer, length, width. Per face: area, layer. Targets: node drop and branch current, both normalised by
  the design's worst drop and total current (labels and errors in µV and µA are reported too).

  **Models** (parameters within ±3%, the same tuning grid, 5 seeds):
  - `node` — GNN on the conductance-weighted node graph.
  - `node_pe` — `node` plus random-walk / Laplacian encodings, a resistive-distance-to-source feature, and the
    face-count and b1 features the cell model sees.
  - `cell` — 0/1/2-cochain network with separate lower and upper operators, using the conductance-weighted B1 and
    the B2 face incidences.
  - `cell_scr` — `cell` with a degree-preserving scramble of B2.
  - `pcg_k` — Jacobi- and IC-preconditioned CG, k iterations, with k chosen to match model wall time.
  - `exact` — the direct solve, for timing only.

  **Splits.** The Track A protocol: mac8 by hash; ws8x8, ws16x16 and cim16x4 held out as whole designs.

  | ID | Hypothesis | Supported if | Killed if |
  |---|---|---|---|
  | P-H1 | Faces carry information a node model cannot be given | `cell` beats `node_pe` on held-out designs, on normalised branch-current MAE **and** top-10% branch-current (EM-proxy) F1, interval excluding 0; `cell_scr` loses the gain | Tie with `node_pe`, or the scramble keeps the gain |
  | P-H2 | The gain grows with holes | On **synthetic cutouts** — real PDNs re-solved after deleting all lower-layer grid inside 0–4 random macro-sized rectangles, labelled synthetic — the `cell` − `node_pe` gap falls monotonically with the number of holes (Spearman ρ ≤ −0.8, 0-vs-4 difference < 0). Real-macro designs are added if die-studio provides them | Flat |
  | P-H3 | Learning is useful at all | At the model's wall time on ws16x16, `cell` or `node` has lower normalised drop MAE than `pcg_k`; **or**, used as a warm start, it cuts PCG iterations to a 1e-8 relative residual by ≥ 30% | `pcg_k` matches at matched time and the warm start saves < 30% |

  Expected outcome, recorded before running: P-H3 is likely to be killed at these sizes (0.3 s exact solve at 250k
  nodes). P-H1 and P-H2 answer the architecture question regardless of P-H3. A P-H3 kill would mean "topology
  helps relative to a node model, but neither beats the solver here", and the report would say so.

  **Out of scope until asked.** Dynamic IR drop (die-studio has VCDs but no decap or transient model here); absolute
  EM limits (SKY130 EM rules not read); ICCAD 2023 / CircuitNet external checks (licence and labels to be read
  first).

  **Compute.** Laptop only; no Actions minutes. The synthetic-cutout re-solves are deterministic and local. Requests
  to die-studio (designs with 0–4 real macros) go through that repo's own session.
- 2026-11-27 — **Track P implementation choices, fixed before any Track P result** (code `chiptdl/pdn_complex.py`,
  `pdn_models.py`, `pdn_train.py`):
  - Parallel branches (the same via listed twice in DEF; 20 on cim16x4) are merged by adding their conductances.
    The solution is identical, and the merge removes spurious 2-cycles. With it, the projection is planar on all 550
    complexes (planar gap 0), every face lifts, and B1·B2 = 0 exactly.
  - Synthetic cutouts: k = 0–4 non-overlapping squares, side 25% of the grid's smaller extent, at seeded random
    positions (sha1 of run and k). They delete met1–met3 nodes and their cells' current, then the grid is re-solved.
  - Under the face rule, b1 of the filled complex has median 0, 1, 2, 3, 3 for k = 0–4 (ws16x16: 0, 23, 45, 52, 76;
    cim16x4 at k = 0: 4). Reported before training.
  - Tuning grid, the same for every model: lr {1e-3, 2e-3, 4e-3} × layers {4, 8}; 40 epochs; seed 0; selection on
    the mac8 validation loss averaged over k = 0, 2, 4. Hidden width matched to `cell` at the same depth (all within
    1.5%). Final runs use 5 seeds.
  - Loss: rel-MSE(drop) + rel-MSE(Ohm current) + 0.1 rel-KCL residual, per graph.
  - Statistics units: the layout for mac8 (11 test layouts); 20 µm spatial blocks for the single-layout designs
    (nodes and branches by position). Node-level resampling would ignore spatial correlation.
  - Metrics: drop MAE as % of the design's worst drop; branch-current MAE as % of the max |I|; top-10% F1 for |I|
    (EM proxy) and for drop (hotspot), with thresholds from each design's full truth and full prediction.
- 2026-11-28 — **Track P results** (`2026-11-28-trackP-results.md`): P-H2 killed, P-H3 killed, P-H1 kill condition
  fires on ws8x8 and ws16x16 (holds on cim16x4 only). Every model is worse than a zero prediction on the ws arrays.
- 2026-11-28 — **Amendment 3 (APPROVED by the user 2026-11-28): Track P2, a physics base with a learned residual, and real
  holes.** Reason: Track P failed at scale, not on topology. The models cannot carry a drop across a 250k-node grid
  in 8 hops, and the one design with real holes is a single layout. TopoDeep's lesson (physics base + learned
  residual) was not applied in Track P; it is here.

  **Base (fixed now).** `strap_base`: the SKY130 grid is met1 follow-pin rails under met4/met5 straps, with met2/met3
  only in via stacks. Each met1 node's current is lumped onto the nearest via-stack landing on the same rail
  (ties to the lower node index). The reduced network (met2–met5 plus landings) is solved exactly. A met1 node takes
  its landing's drop. The residual the models learn is the true drop minus the base, which is mostly the rail drop
  between straps: a local quantity within reach of 8 message-passing hops. The base's own error and time are
  reported as a model.

  **Models.** `node`, `node_pe`, `cell` and `cell_scr` as in Amendment 2 (same features, plus the base drop as a node
  input), predicting the residual. The same loss on the full drop (base + residual), the same tuning grid, 5 seeds,
  and parameter matching. Also `zero` and `strap_base` as baselines.

  **Splits.** Train and validation as in Track P (mac8, ws2x2–ws4x4). Tests: ws8x8 and ws16x16 (already seen in
  Track P: disclosed, not fresh), cim16x4, and **fresh** designs if they exist before training starts:
  - (a) any die-studio v2 runs (ws6x6/os6x6 are mid-scale);
  - (b) real-macro designs, requested from the die-studio session, not built here: a ws4x4 or mac8 base with 0, 1,
    2 and 4 copies of the cim16x4 macro, 3 placements each. Their compute is die-studio's and is asked first.

  | ID | Hypothesis | Supported if | Killed if |
  |---|---|---|---|
  | P2-H1 | A learned residual helps at scale | `cell` or `node` + residual beats both `strap_base` and `zero` on ws8x8 and ws16x16 branch-current MAE, interval excluding 0 | `strap_base` alone ties or wins |
  | P2-H2 | Faces help the residual | The P-H1 rule (cell beats node_pe on current MAE **and** top-10% F1; cell_scr loses the gain) on every held-out design | Any held-out design ties, or the scramble keeps the gain |
  | P2-H3 | Faces help more with real holes | On the real-macro designs (b), the cell − node_pe current-MAE gap falls with macro count: Spearman ρ ≤ −0.8, the 0-vs-4 interval < 0 | Flat. **Not tested** if (b) does not arrive |

  **Reported, not a hypothesis:** base + residual wall time against exact and PCG on ws16x16. P-H3 already answered
  that question for learned models alone.

  **Statistics.** As in Track P: paired hierarchical bootstrap, seeds then units (layouts or 20 µm blocks), 1,000
  draws.
- 2026-11-28 — **Track P2 implementation choices, fixed before any P2 model result** (code `chiptdl/pdn_base.py`,
  `pdn_models.py`, `pdn_train.py --track p2`, `pdn_stats.py --track p2`):
  - Landing: a met1 node with a met1–met2 via. Nearest landing by rail resistance (multi-source Dijkstra over met1
    edges); ties go to the lower index. If a met1 piece has no landing, its nodes go to the nearest landing by
    position, and the count is reported (unit tests: `tests/test_pdn_base.py`).
  - Sanity check of the base alone, run before this entry on 5 complexes (no model involved):
    - drop MAE 0.7–6.6% of the worst drop;
    - base solve 0.11–0.17 s on ws16x16, against 0.24 s for the exact solve. **The base is nearly as costly as the
      exact solve at this size**, so P2 can't claim speed; the report will say so.
  - Inputs: the Track P features plus two node columns in absolute units, `base_uV / 100` and `log1p(inj_uA)`.
    Reason: Track P's normalisations (by total current and √V) change with grid size.
  - Output: a linear head (the residual may be negative), read as µV. Prediction = base + residual on free nodes;
    sources are 0. The loss is Track P's (rel-MSE of full drop and Ohm current, plus 0.1 KCL).
  - Tuning grid, epochs, seeds, splits, matched parameters and the validation rule are Track P's.
  - Baselines `zero` and `strap_base` enter the stats as fixed models. P2-H1 gaps: `cell` − `strap_base`, `node` −
    `strap_base`, `cell` − `zero`, `node` − `zero`. P2-H2 gaps: `cell` − `node_pe` and `cell` − `cell_scr`. Primary
    metric for P2-H1: branch-current MAE at k = 0.
- 2026-11-28 — **A-H2 killed, A-H3 killed, A-H4 not tested** (`2026-11-28-trackA-results.md`). The one per-layer win
  over every matched baseline (cim16x4 vias, RUDY shown) does not survive the scramble, and disappears with RUDY hidden.
- 2026-11-28 — **P2-H1 supported, P2-H2 supported, P2-H3 pending** (`2026-11-28-trackP2-results.md`). Residual
  on strap_base beats strap_base and zero on ws8x8 and ws16x16 at every k; cell beats node_pe and cell_scr on both
  metrics on all three held-out designs (k = 0). Caveats recorded there: 33–47% of the cell − node_pe gain survives
  the scramble; one layout per held-out design; the ws arrays were seen in Track P. No speed claim.
- 2026-11-29 — **P2-H3 implementation choices, fixed before any macro-set result** (code `chiptdl/pdn_macro.py`).
  Set (b) arrived after P2 training: 12 runs, `dr_k{0,1,2,4}_p{0,1,2}` (Die Studio Slurm 2036462, commit da91e23,
  `runs/farmshare/macro-dose/HANDOFF.md`). The macro LEF is byte-identical to cim16x4's. Die Studio reports that the
  three k = 0 runs are identical, and that worst IR drop is at most 0.21 mV and moves more with placement than with
  macro count.
  - The macro runs get their own index (`data/macro_index.json`). They never enter `data/index.json` or
    `data/pdn_index.json`, so they cannot reach a training split. "Macro count" (m) is distinct from synthetic cutouts
    (k): only k = 0 is built for these runs.
  - P2 model weights were not saved. `cell` and `node_pe` are retrained with the identical P2 config: tuning from
    `p2_tuning.json`, the same seeds 0–4 and the same train/val runs. Reproduction is checked against the saved
    `p2_main` validation losses and test predictions before the macro predictions are used. If reproduction fails,
    that is reported and the macro result is labelled accordingly. `node` and `cell_scr` are not retrained, since
    the rule uses only `cell` − `node_pe`. `strap_base` is reported as a fixed reference.
  - Statistics: Track P's paired hierarchical bootstrap with 1,000 draws. Each macro count is one set of its 3 runs
    with **layouts as units** (Track P's rule for multi-layout sets). Spearman ρ is taken over m = 0, 1, 2, 4 on the
    point gaps. The 0-vs-4 interval is the difference of the two counts' bootstrap draws, as in P-H2. The identical
    k = 0 repeats mean the m = 0 interval carries seed variance only; this is disclosed. A 20 µm-block bootstrap is
    reported as a sensitivity analysis and does not change the call.
  - Die Studio v2 pilot runs (set (a)) are not used for P2: they arrived after training, and Amendment 3 admitted
    them only "if they exist before training starts".
- 2026-11-29 — **P2-H3 killed (reversed)** (`2026-11-29-trackP2-H3-results.md`). Retrained models reproduce P2
  exactly. The cell − node_pe current-MAE gap shrinks with macro count: ρ = +0.8, m4 − m0 +0.47 [+0.20, +0.74].
  Block sensitivity analysis: same call. cell still beats node_pe at every m.
- 2026-11-29 — **Amendment 4 (exploratory, no hypotheses, no kill criteria): why the face gain shrinks with
  macros.** Choices fixed before any number is computed (code `chiptdl/pdn_explore.py`). Data: the 12 macro runs and
  the saved P2-H3 predictions (`data/preds/p2_macro`, 5 seeds). No model is retrained. Everything here is labelled
  **exploratory**: it can suggest which reading to test, and cannot support or kill one.
  - Two readings of the P2-H3 reversal. (R1) The face gain comes from a regular mesh, which macros break up. (R2) The
    strap-level base is already less wrong near macros, which leaves less residual to correct.
  - **E1, base error by region.** Each branch is assigned by its midpoint (in projection) and each node by its
    position. Regions come from the hard-macro footprints in the run's DEF (`pdn_train.macro_rects`): *inside*;
    *ring* (0–10 µm outside); *far* (> 10 µm). Reported per region: strap_base current and drop error (Track P
    normalisation: % of max |I| and of max drop); cell and node_pe current error; the gain = node_pe error − cell
    error (positive = faces help); and the relative gain = gain / base current error. **At m = 0** there is no
    macro, so each of the 9 macro layouts' footprints is laid over the m = 0 layout ("would-be" regions) and the
    9 results are averaged.
  - **E2, gain vs local mesh regularity**, per branch midpoint, radius 10 µm. Faces are recomputed by the P2 code
    (`pdn_complex.faces` with the same macro rectangles); the filled count must match the saved complex. Three
    measures: (a) share of faces nearby that are filled; (b) distance to the nearest unfilled face's centroid (a
    "hole"); "no hole" is its own class; (c) the coefficient of variation of nearby face areas, which is defined at
    m = 0 too. Bins: (a) < 1 vs = 1; (b) [0, 10), [10, 20), [20, 40), ≥ 40 µm, none; (c) quartiles pooled over the
    12 layouts. A pooled Spearman between per-branch gain and each measure is also reported, plus the gain by base
    error decile (inside vs outside footprints).
  - Intervals: bootstrap over layouts, then seeds, 1,000 draws (exploratory only).
  - Reading guide, written now. R2 is favoured if base error is lower inside/near footprints than far from them
    *and* the relative gain is similar across regions. R1 is favoured if the relative gain falls near holes or
    irregular faces at matched base error, and falls with face-area irregularity at m = 0 as well. A mix, or
    neither, is a possible outcome and will be reported as such.
  - **E3, warm start (exploratory).** The exact system is Track P's `G_ff d = i_f`, solved by Track P's PCG
    (`pdn_train.pcg`) to ‖r‖ ≤ 1e-8 ‖b‖, with Jacobi (primary) and ILU (drop_tol 1e-4, fill 10; secondary)
    preconditioners. Starts: (a) zero; (b) strap_base; (c) cell = strap_base + residual (each of 5 seeds; median
    reported). Reported per run: iterations, CG wall time (median of 3 repeats, setup excluded), the start's initial
    relative residual, and the final error against `spsolve`. The time to produce each start is reported
    separately: strap_base is timed. The cell forward pass cannot be timed because the retrained weights were not
    saved; this is marked Not tested. Track P found that model warm starts *added* 13–25% Jacobi iterations on
    ws16x16, so no speed-up is expected.
  - **Proposed, not run: a strap-removal dose experiment for Die Studio** (a later confirmatory test). It is
    designed so the two readings predict opposite signs. It is written up in `2026-11-29-amendment4-exploratory.md`.
- 2026-11-29 — **Amendment 4 results (exploratory)** (`2026-11-29-amendment4-exploratory.md`). R2 (base already
  right near macros) holds only inside footprints (≤ 2% of branches). The face gain falls with face-size irregularity,
  at m = 0 too, which partly supports R1. It also halves far from macros, which suggests distribution shift (R3, not
  pre-registered; no training layout has a macro). Warm start: at most −11% Jacobi iterations (+11% at m = 0), and
  the direct solve is faster; no speed case. The strap-removal experiment is proposed, not run.
- 2026-11-29 — **v2 replication pre-registration drafted, not approved** (`2026-11-29-v2-replication-preregistration.md`).
- 2026-11-29 — **Amendment 5: the v2 hole rule, fixed before any Die Studio v2 or strap-removal data exists.**
  Code `chiptdl/beta1.py` (rule id `v2-minimal-cell-2026-11-29`), tests `tests/test_beta1.py`, and v1 values
  `tests/fixtures/beta1_v1.json`, which hold all 122 v1 runs.
  - b1 is computed from the extracted power-grid topology alone. No macro footprint, LEF obstruction or design intent
    is read. A face of the planar projection is **filled** only if it is a minimal mesh cell bounded by intact straps:
    a rectangle that no lattice line (any y carrying a horizontal wire, any x carrying a vertical wire) passes
    strictly inside. Every other cycle is a hole: b1 = (E − V + b0) − #filled. A macro cutout and a power-grid cut
    rectangle (Die Studio arm b) are treated identically, and so are a cutout in mid-die and one against the core edge.
  - One variant was rejected while writing the rule. It counted a line only if its wire continued on both sides of
    the face. That variant leaves faces over a macro filled when the macro abuts the core edge (cim16x4: 6 holes vs
    24), so the result would depend on position.
  - **v1 values under this rule:** 0 on every design with no macro (110 runs and the 3 dr_k0 runs). cim16x4: 24 (old
    rule 4). dr_k1: 30–36; dr_k2: 60–72; dr_k4: 120–144. Every old-rule hole is also a v2 hole. Computed after the
    P2-H3 results; this does not change the P2-H3 call, which was registered on macro count.
  - The CLI (`python -m chiptdl.beta1 --def <DEF> [--power …]`) gives the same b1 with or without cell taps, so Die
    Studio can compute it at generation time from `2_floorplan`.
  - The rule applies to every v2 and strap-removal analysis. The P2 complexes used in round 3 keep the old fill rule;
    they are not rebuilt.
- 2026-11-29 — **Strap-removal set requested from Die Studio (exploratory analysis).** The design is the one in
  `2026-11-29-amendment4-exploratory.md` (24 runs, 2 bases × s ∈ {0, 1, 2, 4} × 3 locations, placement fixed,
  PSM + die_extract only). The "gap rule" there is replaced by the Amendment 5 rule. The training-with-holes arm is
  included: frozen P2 config; strap-removed layouts of one base are added to training, and testing is on the other
  base. Labelled **exploratory**.
- 2026-11-29 — **Power-source model: change pending.** Die Studio reports that OpenROAD PSM defaults to
  `-source_type BUMPS` (140 µm pitch), while chip-tdl holds every top-layer VDD pin node at 1.8 V. This is the likely
  cause of the −3.5% to +13% worst-drop gap. Die Studio will measure it on the 12 v1 ODBs. chip-tdl then adopts the
  agreed source model for all v2 and strap-removal labels and records it here. Round-3 labels are not changed. Per-node
  voltages for Die Studio v2 come from an exact solve of PSM's exported network (`write_pg_spice`), checked against
  PSM's terminal voltages.
- 2026-11-29 — **v2 replication pre-registration approved** with the user's decisions
  (`2026-11-29-v2-replication-preregistration.md`): Option B (P2's roles) is confirmatory and Option A is secondary
  with no claims; held-out designs remain the same 3 layouts. Minimum effects: −0.25 pp for the learned correction;
  −0.15 pp and +0.02 F1 for faces. Runs on FarmShare. Weights, configs and seeds are saved for every model. Packages
  are pinned (`requirements-v2.lock`) and not upgraded until v2 is done.
- 2026-11-29 — **v2 replication run and evaluated** (`2026-11-29-v2-replication-results.md`). FarmShare job 2038157,
  81/81 tasks completed; statistics by `chiptdl.v2_stats --draws 2000` with no change to the pre-registered rules.
  C1–C5 all supported. The platform check (P2 cell seed 0 retrained on FarmShare) gave validation loss 0.155 against
  P2's 0.137; reported, not gating, and v2 numbers are compared only with v2 numbers.
- 2026-11-29 — **Amendment 6: D3, routing blockages over plain logic (fixed before any Die Studio v2 data).** Under
  the Amendment 5 rule, a met1–met3 blockage rectangle that interrupts rails over plain logic (no macro) **counts as a
  hole**, exactly as a macro that removes rails does. This is not a new rule: Amendment 5 reads only the extracted
  grid, so it cannot tell a blockage from a macro. The amendment states it and tests it. Tests
  (`tests/test_beta1.py`, Tested, `.venv/bin/python -m pytest -q tests/test_beta1.py`, 133 passed):
  - toy grid: met1 rails cut over one cell column → b1 = 1 (reason `missing_h`);
  - v1 grid `dr_k0_p0` (no macro, b1 = 0): met1 rails removed over a 20 µm box → b1 = 1 (`missing_h`), planar_gap 0.
- 2026-11-29 — **Source model for the Die Studio macro-dose v2 labels: OpenROAD's bump model.** Die Studio will run
  PSM with its bump source model (280 µm bumps, as Die Studio states it) on the macro-dose v2 set. chip-tdl adopts the
  same model for those labels:
  - the source nodes are read from PSM's exported network (`write_pg_spice`), not re-derived, so chip-tdl and PSM use
    the same sources by construction;
  - per-node voltages come from an exact sparse solve of that network. Acceptance per run: worst drop within 1% of
    PSM's, reported for every run; a run that fails is listed and excluded, not refit;
  - the parser for the exported network is not written yet and needs one sample file from Die Studio.
  The earlier Die Studio note gave PSM's default bump pitch as 140 µm; the 280 µm figure is recorded as Die Studio
  states it, and the label is whatever PSM's exported sources are. The v2 replication keeps P2's labels (every
  top-layer VDD pin at 1.8 V) unchanged. Round-3 labels are unchanged.
- 2026-11-29 — **Strap-removal set: what Amendment 5 calls it depends on what is removed (check, Tested).** A request
  to relabel the set as a mesh-regularity test (larger filled faces, no holes) was checked on the v1 grid `dr_k0_p0`
  before relabelling (`pytest tests/test_beta1.py -k v1_grid_cuts`):
  - removing **one met4 segment between two adjacent met5 crossings**, the design sent to Die Studio, gives **b1 = 6**:
    the rest of that strap's line crosses the merged faces (`missing_v`). That is a hole test;
  - removing the **whole met4 strap** die-wide gives b1 = 0: larger filled faces, a mesh-regularity test.
  The label is therefore not changed until the removal type is confirmed. If Die Studio removes segments, the set
  stays a hole test; if it removes whole straps, it becomes a mesh-regularity (uneven face size) test. Either way the
  analysis stays exploratory.
- 2026-11-29 — **Amendment 7: strap-removal set, two removal types and two source models (fixed before any
  strap-removal data).** Replaces the "label pending" entry above. Exploratory, as before.
  - **Two arms on the same bases, locations and placement.** Bases `dr_k0_p0` and ws4x4 run 46005759850; doses
    s ∈ {0, 1, 2, 4}; the same 3 seeded locations per dose for both arms. That is 24 runs per arm, 48 in all. The
    s = 0 runs are shared by construction, but each arm keeps its own copy so that the two arms are processed alike.
    - **Segment removal (hole test):** remove s met4 segments, each between two adjacent met5 crossings. Under
      Amendment 5, one such segment on `dr_k0_p0` gives b1 = 6 (`missing_v`).
    - **Whole-strap removal (regularity test):** remove the s met4 straps that contain those segments, along their
      whole length. Under Amendment 5 this gives b1 = 0 (larger filled faces, uneven face sizes).
    - Both cases are tests in `tests/test_beta1.py` (`test_v1_grid_cuts`). β₁ is computed for every run with
      `chiptdl.beta1` and reported. A run whose β₁ contradicts its arm (a hole-arm run with b1 = 0 for s > 0, or a
      regularity-arm run with b1 > 0) is reported and kept, and is not moved between arms.
  - **Labels under both source models**, built from the same runs:
    - **P2's model** (every top-layer VDD pin at 1.8 V) is **primary**: it is used for the training-with-holes arm,
      so the added layouts match P2's training labels, and for the primary dose analysis.
    - **OpenROAD's bump model** (sources read from PSM's exported network, per-node voltages from an exact solve,
      worst drop within 1% of PSM's) is **secondary**: the dose analysis is repeated on it and reported beside the
      primary. Where the two disagree in sign, both are reported and the primary decides the reading.
  - The training-with-holes arm runs once per removal type: the frozen P2 config, with one base's strap-removed
    layouts of that type added to training, and testing on the other base.
- 2026-11-29 — **Addition to Amendment 7: a matched control for the training-with-holes arm (fixed before any
  strap-removal data).**
  - **Control.** For each removal type, a control model is trained with the same frozen P2 config, training set, epoch
    count and seeds as the arm. The only change is that the added layouts are the **unmodified** layouts of the same
    base (s = 0) instead of its strap-removed layouts. The number of added layouts is matched by repeating the s = 0
    layout, so the arm and the control see the same base the same number of times; only the removed straps differ.
  - **Test.** Both are tested on the same other base, at every dose and location.
  - **Effect of training with holes**, per removal type and per dose: (arm − control) in current MAE and F1 on the
    other base, paired by seed. Ten seeds; the exact paired sign-flip p and a bootstrap interval are reported. These
    are descriptive, because the analysis is exploratory.
  - The arm's comparison with the plain P2 model is still reported, but the arm − control difference is the reading.
- 2026-11-29 — **Network reader for PSM's export written and checked on Die Studio's sample (Tested).**
  `chiptdl/pg_export.py` reads `pg_VDD.sp(.gz)` (format: `~/die-studio/docs/formats/pdn-export.md`), solves it exactly
  with the V-line sources held at their voltage, and applies the pass check kept from Amendment 6: exact worst drop
  within 1% of PSM's. PSM's worst drop is taken from its per-terminal voltages (`inst_voltage`), which carry more
  digits than the printed report. It is written independently of Die Studio's reader, so each checks the other.
  On the sample (`dv2c_q4_k0`, 10 ns; `.venv/bin/python -m chiptdl.pg_export <sample dir> --psm-printed 0.0218`):
  - counts match Die Studio's `meta.json`: 270,227 nodes, 274,801 resistors, 23,541 sinks (12 negative, kept), and
    12 sources, all at 1.8 V;
  - exact worst drop 21.783 mV; PSM from terminals 21.783 mV (relative difference 1.3e-5); PSM printed 21.8 mV
    (7.7e-4). **Pass.** KCL residual 5.5e-10 relative;
  - all 186,675 terminal points match PSM's per-terminal voltages within 1.2 µV (PSM writes 6 decimals);
  - the node voltages agree with Die Studio's `node_voltage.npz` exactly (max difference 0 V).
  - Two node names are `BPinNode_met5_*` (the VDD block pins, one resistor each). They are not in the format doc and
    are read as grid nodes.
  - **The export is not a planar drawing of the grid.** PSM places via-stack nodes up to 1.7 µm (met1–met2) and 5 µm
    (met4–met5) from the crossing, so the projected edges cross, and the face rule fails on it (planar_gap 210).
    β₁ is therefore computed from the DEF, as Amendment 5 already specifies (`chiptdl.beta1 --def`). The export gives
    the labels. A test records this (`tests/test_pg_export.py`).
  - Open, needed before v2 training: mapping export node voltages and branch currents onto the DEF-derived grid's
    nodes and edges. Not done; nothing is trained on export labels yet.
- 2026-11-29 — **Source models, corrected from Die Studio's measurement.** The earlier entry's "PSM default BUMPS, 140 µm
  pitch" was wrong for the runs chip-tdl has:
  - v1 macro-dose and strap-removal runs had no bump file. PSM held **every met5 VDD node** at VDD (1,026 source
    nodes on `dr_k0_p0`, at the 27.2 µm met5 pitch).
  - Macro-dose v2 runs use 280 µm VDD bumps (`-vsrc`), which PSM attaches as 12 source nodes on the two met5 stripes
    in the sample. On that grid the two models differ: worst drop 21.78 vs 18.66 mV at k = 0 (Die Studio's numbers).
  - Die Studio will re-run IR analysis on the strap-removal runs with the bump file, so both label sets of Amendment 7
    will exist.
- 2026-11-29 — **The v1 +13% worst-drop mismatch: cause open.** Since the v1 runs had no bump file, bump spacing does
  not explain it. Die Studio is comparing node by node. One untested candidate: chip-tdl holds the nodes of the VDD
  pin shapes (DEF PINS) at VDD, while PSM held every met5 VDD node. No label is changed.
- 2026-11-29 — **Die Studio's D3 question is answered by Amendment 6** (blockage rectangles that interrupt met1–met3
  rails count as holes). For the record, Die Studio reports that on the 2-stripe v2 grid, removing met4 strap
  intervals over plain logic gives b1 = 0 in all 22 connected candidates. That follows from the rule: without a strap
  on the far side, the removal opens the cycles instead of enclosing a hole. Its proposed arm (b), rectangles that
  remove the met1–met3 rails and straps inside them, gives holes under Amendment 6.
- 2026-11-29 — **The v1 +13% worst-drop mismatch: cause found; the "cause open" entry above is closed.** PSM does not
  put a node at each via. It attaches the via to an existing nearby node, about 0.9–2.7 µm away. With the vias
  moved back to their DEF positions, the ratio is 0.994 (dr_k4_p1) and 1.002 (dr_k0_p0). Reference:
  `~/die-studio/docs/solutions/2026-11-29-psm-via-snapping.md`. Sources, resistances, current attachment and macro
  current were each ruled out there. No label was changed.
- 2026-11-29 — **Amendment 8: one label definition for all data; validation against PSM with vias restored; macro
  currents.**
  - **One label definition** for P2, the v2 replication, Die Studio's macro-dose v2 and the strap-removal set:
    chip-tdl's own extraction of the DEF power grid, with every via at its DEF position (`chiptdl.pdn.build`), solved
    exactly. **Sources** are the nodes OpenROAD's export holds at VDD: every met5 VDD node for runs without a bump
    file, and the bump nodes (the export's V lines) for bump runs. Nothing is trained or tested on PSM's snapped
    network. The export is used only for sources and validation.
    - Check (Tested): in all 571 existing labels the sources are exactly the met5 nodes, so the existing no-bump
      labels already follow this source rule.
    - For bump runs, a bump node is matched to the chip-tdl met5 node at the same point, or the met5 wire through it
      is split. This is not yet implemented, since no bump-run DEF has arrived.
  - **Validation.** Reference: PSM's exported network with each via moved back to its DEF position, solved exactly
    (`chiptdl/pdn_validate.py`). It is written independently of Die Studio's restore and takes each via's position
    from the DEF. **Gate: label worst drop within 1% of the restored PSM worst drop.** The raw ratio (label / PSM as
    exported) is recorded for every run as a reported limitation of PSM, not a gate. A run that fails the gate is
    listed and excluded from new analyses, not refit.
  - **First result, the 12 v1 macro-dose labels** (Tested: `PYTHONPATH=. .venv/bin/python
    scripts/validate_v1_restored.py`, output in `data/validate_v1_restored.json`). The raw ratio is 0.965–1.131.
    Restored, it is 0.982–1.011, and **9 of 12 pass**. The 3 that fail are dr_k1_p1 (0.9825), dr_k2_p1 (0.9820) and
    dr_k4_p0 (1.0114). This restore agrees with Die Studio's on the two runs both report (dr_k4_p1 0.9939 vs 0.994;
    dr_k0_p0 0.9982 vs 1.002). Die Studio's untested candidate for the remainder is current attachment: chip-tdl
    draws each cell's current at its centre on the rail, PSM at the pin.
    - These runs were used in P2-H3, which was evaluated before this gate existed; its result is not revised. The
      exclusion applies from now on.
    - The 549 GitHub runs (P2 and the v2 replication) have no PSM export, so they cannot be validated this way until
      Die Studio exports them. Their only check is the raw P2-era comparison (worst-drop ratio median 1.015).
  - **Macro currents.** From now on every label includes the current of every hard macro (CIM and SRAM), as PSM does.
    **Existing labels omitted it** (`pdn.build` skips CLASS BLOCK instances; Tested: `PYTHONPATH=. .venv/bin/python
    scripts/macro_current_audit.py`, output in `data/macro_current_audit.json`):
    - cim16x4 (P2 and v2 test design, used in C5): 0.111 mA of 0.355 mA omitted (31%);
    - dr_k1: 6%; dr_k2: 10–11%; dr_k4: 18–19% of total current;
    - every other label has no hard macro and is unaffected.
    - **Effect, measured on PSM's restored network with vs without the macro sinks (9 macro-dose runs):** worst drop
      unchanged. Current MAE 0.013% (k = 1) to 0.066% (k = 4) of max |I|, and top-10% branch F1 0.980–0.996. The
      macro current runs up the macro's own met4 pin to the met5 sources, so other branches barely change. That pin
      piece, however, becomes the largest current in the grid. For scale, the models' errors are about 0.4–0.6% MAE.
      cim16x4 has no export, so its effect is not measured; its share (31%) is larger.
    - Past labels are not changed. Correcting them, and re-scoring any result, needs its own amendment.
  - **Open, needed before any label with macro current is built:** PSM models the macro's VPWR pin (a met4 rectangle,
    for CIM 1.6 × 139.4 µm) as a met4 wire joining the vias above it, and draws the macro current at the pin's centre.
    chip-tdl's DEF extraction has no pin wire: the vias over the macro land on isolated met4 nodes. Whether the pin
    shape joins the label grid, and whether β₁ (Amendment 5) is computed with or without it, is a decision still to
    be made and recorded here.
- 2026-11-29 — **Amendment 9: hard-macro power pins in the label grid; the three failing runs; current-attachment
  diagnostic; GitHub-export sample; cim16x4 sensitivity plan.** Decided by the author on 2026-11-29, before any label
  with macro current, any GitHub-run export or the cim16x4 export exists.
  - **Macro pins (label definition, all labels built from now on).** Each POWER pin rectangle of a hard macro (LEF
    CLASS BLOCK) on a routing layer becomes a wire on that layer in the label grid: centre line along the long side,
    width the short side, resistance as any wire of that layer (met4: 0.0504 Ω/sq). DEF vias landing on it split it.
    The macro's current I = P / VDD (OpenROAD `report_power`, die_extract) is drawn at the pin rectangle's centre. This
    matches how PSM models the pin. Code: `pdn.build(..., macro_pins=True)`, `chiptdl.pdn_dataset --macro-pins`;
    pin pieces are flagged (`PDN.pin`, saved as `pin`). The default `macro_pins=False` reproduces every existing label
    exactly (Tested, `tests/test_macro_pin.py`).
  - **β₁ stays on the DEF power wiring, without the pin** (Amendment 5's rule, `chiptdl/beta1.py`, builds without
    pins). Reason: the pin is a cell's own geometry, not part of the routed grid. Joining it adds cycles over the macro
    (4 per CIM macro: label-network cycle rank 1,944 → 1,948 on dr_k1_p0 and 1,470 → 1,486 on dr_k4_p1, which has four
    macros). Those would count as holes or regularity changes that come from the macro library, not from the grid,
    and they would change the committed Amendment 5 hole counts. A label's `b1_skeleton` is computed without the pin
    pieces (`pdn.without_pins`, tested equal to the no-pin build). The difference is recorded: **label network =
    grid + pin; β₁ network = grid only.**
    - Check on dr_k1_p0 and dr_k4_p1 (Tested, scratch script, numbers in this entry): with the pin, the unattached
      current falls from 0.111 / 0.446 mA to 0 (to 3e-11 A). The worst drop is unchanged (131.374, 95.222 µV), and the
      largest pin-piece current is 0.0997 mA. Against PSM with vias and pin links restored (see the diagnostic
      below), the ratio is 0.9992 and 0.9999.
  - **The three failing v1 runs** (dr_k1_p1, dr_k2_p1, dr_k4_p0) are excluded from new analyses, as Amendment 8 set.
    The diagnostic below does not reinstate them.
  - **Current-attachment diagnostic (no label changed).** Tested: `PYTHONPATH=. .venv/bin/python
    scripts/diag_pin_attachment.py`, output in `data/diag_pin_attachment.json`.
    - *Label side.* All 439 standard cells in the SKY130 HD LEF have a met1 VPWR pin spanning the full cell width,
      centred on the cell. Drawing current at the pin position is therefore identical to the existing labels (cell
      centre on the rail). In PSM's export, every sink's ITermNode is also at the cell centre (5,623 of 5,623 on
      dr_k0_p0).
    - *Reference side.* The difference is in how PSM links the pin to met1. Each ITermNode joins the nearest existing
      met1 node by 1 mΩ, which is snapped like the vias: median 0.92 µm, max 1.61 µm away, for about half the links.
      With those links also moved back to the rail at the pin position (`pdn_validate.restore(..., iterms=True)`,
      tested on a toy network), on top of Amendment 8's via restore:

      | run | raw | vias restored (Amendment 8) | vias + pin links |
      |---|---|---|---|
      | dr_k0_p0 | 1.0600 | 0.9982 | 0.9958 |
      | dr_k0_p1 | 1.0600 | 0.9982 | 0.9958 |
      | dr_k0_p2 | 1.0600 | 0.9982 | 0.9958 |
      | dr_k1_p0 | 1.0280 | 0.9985 | 0.9992 |
      | dr_k1_p1 | 0.9987 | 0.9825 (fail) | 0.9938 |
      | dr_k1_p2 | 0.9977 | 0.9948 | 0.9978 |
      | dr_k2_p0 | 0.9651 | 0.9952 | 0.9960 |
      | dr_k2_p1 | 0.9955 | 0.9820 (fail) | 0.9946 |
      | dr_k2_p2 | 1.0700 | 0.9957 | 0.9960 |
      | dr_k4_p0 | 1.0188 | 1.0114 (fail) | 0.9965 |
      | dr_k4_p1 | 1.1306 | 0.9939 | 0.9999 |
      | dr_k4_p2 | 1.0850 | 0.9957 | 0.9969 |

      **All 12 pass the 1% gate (0.9938–0.9999).** Per run, 2,764–3,908 links find no rail piece at the pin position;
      on dr_k1_p1 those carry 16 sinks and 0.8% of the current (they sit 0.31 µm off the rail centre line), and they
      are left as PSM put them.
  - **GitHub-run exports: a sample first.** The frame is the 549 runs of `data/v2/index.json`, which include P2's
    runs. Stratified, seed 20261129, 30 runs: all four one-layout designs (cim16x4 first, then ws8x8, ws16x16,
    array4x4), then the families in proportion (mac8 15, ws2x2 4, ws3x3 4, ws4x4 3). The list was drawn before any
    export: `.venv/bin/python scripts/github_export_sample.py` → `docs/research/2026-11-29-github-export-sample.json`.
    - **The sample fails if any sampled run fails the 1% gate**, under the reference in force when the exports arrive
      (Amendment 8, or Amendment 10 if adopted; both ratios and the raw ratio are reported). Then all 549 are
      requested. If it passes, the other 519 are not exported.
    - No P2 or v2 verdict is revised by the sample result. A revision would need its own amendment.
  - **cim16x4 sensitivity analysis** (pre-registered here and in
    `2026-11-29-v2-replication-preregistration.md`, "Addendum: cim16x4 macro-current sensitivity"). The v2
    confirmatory analysis stands as pre-registered and C5 is not re-judged.
- 2026-11-29 — **Amendment 10 (PROPOSED, not adopted; awaiting the author's approval): the validation reference also
  restores PSM's cell-pin links.** Amendment 8's reference moves PSM's vias back to their DEF positions. Under this
  proposal it would also move each ITermNode → met1 link back to the rail at the pin position, for all future
  validation (strap-removal, macro-dose v2, the GitHub sample).
  - Reason: the link snap is the same PSM discretisation as the via snap, and with both restored all 12 v1 runs pass
    (Amendment 9 diagnostic).
  - **Effect on labels, P2 included: none.** The labels already draw current at the pin position (all 439 cells'
    pins are centred), so no label changes. Only the reference changes. P2 verdicts are not revised. The three runs
    stay excluded.
- 2026-11-30 — **Amendment 10 adopted** (the author, 2026-11-30), as proposed above, for future data only.
  - From now on, the validation reference is PSM's exported network with vias **and** cell-pin links (ITermNode → met1)
    moved back to their true positions (`pdn_validate.validate(..., iterms=True)`), solved exactly. Gate: label worst
    drop within 1% of that reference. The raw ratio is still recorded.
  - No label changes and no P2 or v2 verdict changes. The three runs that failed under Amendment 8 (dr_k1_p1,
    dr_k2_p1, dr_k4_p0) stay excluded.
  - **Known limitation:** about 3,000–3,900 pin links per run cannot be moved back, because no met1 rail piece runs
    through the pin position (they sit 0.31 µm off the rail centre line). They stay where PSM put them. On dr_k1_p1
    they carry 16 sinks and about 0.8% of the current.
- 2026-11-30 — **Amendment 11: the GitHub-sample rule** (replaces "the sample fails if any sampled run fails" in
  Amendment 9). Committed before any GitHub-run export exists.
  - The 30-run sample (`docs/research/2026-11-29-github-export-sample.json`) is validated under Amendment 10's
    reference. **The sample passes if at least 28 of 30 runs pass the 1% gate and none of cim16x4, ws8x8, ws16x16 or
    array4x4 fails.** Otherwise all 549 GitHub runs are exported and validated.
  - Either way, every failing run is listed and excluded from new analyses. No P2 or v2 verdict is revised without
    its own amendment.
