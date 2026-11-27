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
