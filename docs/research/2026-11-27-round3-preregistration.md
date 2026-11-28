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
