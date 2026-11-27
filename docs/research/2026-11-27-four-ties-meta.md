# Every matched ablation so far: TopoFlow, TopoDeep, chip-tdl (Phase 0 audit)

**Label:** Read (TopoFlow and TopoDeep notes, quoted with their own seeds and spreads) and Tested (chip-tdl,
re-run from scratch for this audit with 5 seeds and 95% hierarchical bootstrap intervals, `chiptdl/stats.py`).
2026-11-27.

## Headline: the record is not "four ties"

The higher-order level **beat** its capacity-matched lower-order ablation on every *meshed* power-grid comparison, and
**tied or lost** everywhere the complex has no cycles for the higher level to carry (b₁ = 0):

| Domain | First Betti number of the complex the higher level acts on | Higher level vs its matched ablation |
|---|---|---|
| Wind on an icosphere (TopoFlow) | 0 (a sphere: a wind 1-cochain is gradient + curl only) | tie (one seed, one epoch) |
| Meshed grids, IEEE 14 / 118 (TopoDeep) | > 0 (69 independent loops at 118) | **TDL better** in 5 of 6 comparisons, tie on one mean |
| Radial feeder, IEEE 33 (TopoDeep) | 0 (a tree: L1_up = 0) | tie |
| Chip layouts, filled tile / voxel lattices (chip-tdl) | 0 (contractible) | tie or slightly worse |

What TopoDeep's TDL lost to was a *different* baseline: an MLP with a fixed-size, whole-grid input. Against a model with
the same message-passing budget and no 2-cells, the 2-cells helped. So the pattern is not "higher order never helps";
it is closer to **"the higher level helps over its matched ablation when the target lives in a cycle space the complex
actually has"**. That matches the Hodge argument the user's literature note gives (harmonic and curl flows need cycles;
a filled lattice has none), and it rewrites H6 in the pre-registration.

## The full table

Δ = TDL − matched ablation (negative = TDL better, for errors). "Aggregates" = whether the ablation's inputs already
carried hand-built summaries of the information the higher level is meant to supply.

| # | Project / task | Metric | TDL | Matched ablation | Best other baseline | Seeds / interval | Aggregates in inputs | Verdict |
|---|---|---|---|---|---|---|---|---|
| 1 | TopoFlow: stagnation persistence, icosphere L5, ERA5 2019 | AP ↑ | 0.351 | 0.353 (vertex GNN) | logistic 0.291 | 1 seed, 1 epoch, none | yes (wind speed, current stagnation map) | tie, unreplicated |
| 2 | TopoDeep: IEEE 14 sandbox, held-out topologies | MAE pp | 4.30 ± 0.05 | 5.71 ± 0.16 (vertex, width-matched) | MLP 3.48 ± 0.19 | 3 seeds, ± sd | no | **TDL better** (~10 sd) |
| 3 | TopoDeep: IEEE 118, no physics base | MAE pp | 6.70 ± 0.16 | 6.83 ± 0.08 | MLP 6.09 | 3 seeds | no | tie on mean; TDL better RMSE 12.11 vs 12.76 and overload recall |
| 4 | TopoDeep: IEEE 118 + DC residual | MAE pp | 1.66 ± 0.05 | 1.77 ± 0.03 | MLP 1.47 | 3 seeds | DC flow | **TDL better** (~2 sd) |
| 5 | TopoDeep: IEEE 118, DC hybrid (TopoNet-Phys) | MAE pp | 1.34 | 1.42 | MLP 1.47 | 3 seeds | DC + Hodge parts | **TDL better**, and best overall |
| 6 | TopoDeep: IEEE 118, linear-AC hybrid | MAE pp | 1.02 (0.98–1.06) | 1.13 (1.09–1.17) | MLP 0.93 | 3 seeds, range | linear AC + Hodge parts | **TDL better**; MLP best |
| 7 | TopoDeep: IEEE 33 radial reconfiguration | loss kW | 6.63 | 6.34 | – | 1 run | – | tie (b₁ = 0, expected) |
| 8 | TopoDeep: changing lines, multi-grid, held-out openings (118) | MAE pp | 0.506 | 0.550 | pooled 0.656 | 3 seeds, sd ≈ 0.01 | linear AC | **TDL better** |
| 9 | TopoDeep: changing lines, new lines (30 / 118) | MAE pp | 0.614 / 0.632 | 0.577 / 0.663 | – | 3 seeds | linear AC | mixed |
| 10 | TopoDeep: changing lines, unseen grids (39) | MAE pp | 11.5 | 6.1 | linear AC 5.4 | 3 seeds | linear AC | ablation better (TDL transfers worst) |
| 11 | chip-tdl r1: per-net parasitics, RUDY shown | MAPE % | see below | hypergraph | MLP | 5 seeds, bootstrap | yes | tie or **slightly worse** |
| 12 | chip-tdl r1: per-net parasitics, RUDY hidden | MAPE % | see below | hypergraph | – | 5 seeds, bootstrap | no | **TDL better on coupling C** (mac8, cim16x4); worse on length / R |
| 13 | chip-tdl r2: per-net layer split, 3D voxels | layer error % | see below | hypergraph | MLP | 5 seeds, bootstrap | yes | tie in-family, **slightly worse** on unseen arrays |

## chip-tdl, reproduced with intervals (Tested)

Reproduced from scratch on 2026-11-27: complexes rebuilt from the DEF/SPEF, 150 epochs, 5 seeds. The dataset is now 75
runs (die-studio added ws2x2, ws3x3 ×3, a second ws4x4 and two mac8 runs since round 2; all go to training). Because
the mac8 split ranks setting hashes, the added runs moved a few layouts between splits; round 3 switches to a fixed
hash threshold (pre-registration amendment). Intervals: the unit is the layout for mac8 (13 test layouts) and **the
net** for the single-layout unseen designs, so those intervals cover seeds and nets, not designs.

Paired gaps, TDL minus hypergraph (percentage points, 95% interval; negative favours TDL):

| Comparison | Set | Wire length | Total C | Coupling C | R |
|---|---|---|---|---|---|
| r1 CCNN − HGNN, RUDY shown | mac8 | +0.34 [+0.12, +0.52] | +0.16 [−0.09, +0.41] | +0.02 [−0.86, +0.77] | +0.22 [+0.08, +0.36] |
| | ws8x8 | +0.45 [+0.11, +0.82] | +0.34 [−0.05, +0.71] | +0.94 [+0.49, +1.36] | +0.26 [+0.12, +0.41] |
| | ws16x16 | +0.47 [+0.21, +0.81] | +0.30 [+0.01, +0.60] | +0.51 [+0.13, +0.98] | +0.24 [+0.15, +0.32] |
| r1 CCNN − HGNN, RUDY hidden | mac8 | +0.39 [+0.09, +0.72] | −0.24 [−0.73, +0.22] | **−2.23 [−3.99, −0.77]** | +0.48 [+0.31, +0.69] |
| | ws8x8 | +1.27 [+0.77, +1.71] | +0.82 [+0.41, +1.21] | −0.74 [−2.25, +0.83] | +0.97 [+0.67, +1.26] |
| | ws16x16 | +1.23 [+0.82, +1.62] | +0.74 [+0.44, +1.05] | −0.63 [−2.35, +0.83] | +1.01 [+0.68, +1.28] |
| | cim16x4 (203 nets) | +0.73 [−0.39, +2.84] | **−3.01 [−5.51, −0.74]** | **−47.0 [−98.3, −11.9]** | +0.58 [−0.79, +2.29] |

| r2 layer split (layer-split error, pp) | mac8 | ws8x8 | ws16x16 | cim16x4 |
|---|---|---|---|---|
| Physics | 28.81 [28.27, 29.38] | 29.92 [29.71, 30.14] | 30.04 [29.94, 30.14] | 34.10 [31.88, 36.38] |
| MLP | 10.22 [9.64, 11.11] | 11.93 [11.78, 12.10] | 12.02 [11.93, 12.11] | 7.45 [5.84, 9.14] |
| Hypergraph | 8.70 [8.02, 9.78] | 10.45 [10.29, 10.63] | 10.62 [10.47, 10.77] | 6.72 [5.23, 8.44] |
| CCNN 2D | 8.84 [8.14, 9.95] | 10.59 [10.41, 10.79] | 10.83 [10.66, 11.01] | 6.34 [5.13, 7.69] |
| CCNN 3D | 8.81 [8.15, 9.86] | 10.85 [10.50, 11.16] | 11.04 [10.72, 11.35] | 6.43 [5.14, 7.96] |
| 3D, no vertical messages | 8.91 [8.20, 10.07] | 10.87 [10.59, 11.18] | 11.10 [10.78, 11.52] | 6.92 [5.61, 8.40] |
| Gap 3D − HGNN | +0.10 [−0.06, +0.27] | +0.40 [+0.10, +0.71] | +0.42 [+0.08, +0.76] | −0.29 [−1.76, +1.12] |
| Gap 3D − flat 3D (vertical messages) | −0.11 [−0.33, +0.06] | −0.02 [−0.50, +0.44] | −0.06 [−0.64, +0.47] | −0.49 [−1.43, +0.64] |

Upper-layer F1: hypergraph 0.52 / 0.49 / 0.47 on mac8 / ws8x8 / ws16x16; every gap to it is within ±0.02 except
+0.02 [+0.00, +0.03] for 3D on ws16x16. Vias: the hypergraph is best everywhere (3D +0.5 pp).

**Reading.** With more seeds and intervals, chip-tdl's "ties" are mostly small, significant *losses* of the higher
levels on the unseen arrays (+0.2 to +0.5 pp), a tie in-family, and two real wins, both on coupling capacitance with
RUDY hidden (mac8 −2.2 pp; cim16x4 −3.0 pp total C and −47 pp coupling, on 203 nets). The 3D vertical messages are
never distinguishable from no vertical messages. The hypergraph-over-MLP gap is large and significant everywhere
(−1.4 to −1.5 pp layer split, −4 to −5 pp wire length).

## Audit findings that change round 3

1. **Betti numbers.** Every chip-tdl complex is a filled lattice: b₁ = 0 on all 8 designs. There is no harmonic
   space for a higher level to use. The planned "macros as holes" test needs designs whose macros are visible to
   the complex.
2. **cim16x4's macros are invisible.** Its CIM macro has no LEF in the standard-cell library (Die Studio models it as
   an abstract outline), so every tile reports zero macro area. The cim16x4 coupling win above is therefore not a
   macro-hole effect. Round 3 must read macro outlines from the DEF and Die Studio's abstract LEFs.
3. **Implementation gaps** against the user's checklist: only nets have a LayerNorm (cells and tiles do not);
   net-to-tile messages are unnormalised sums while tile-to-net messages are means; tile features are partly lifted
   from nets (RUDY) rather than native; tiles have no absolute coordinates (only distance to the die edge), so the
   lattice interior is a regular, locally identical complex, a known message-passing blind spot. Up and down
   neighbourhoods do have separate weights (concatenated inputs, not summed). No gradient or message-share logging yet.
4. **Split stability.** mac8 splits depend on the set of runs present; fixed in round 3.
5. **TopoFlow's row is not evidence either way**: one seed, one epoch, no interval.

## Sources

TopoFlow: `~/topoflow/docs/research/2026-11-25-closure-mars-tdl-first-results.md` §4. TopoDeep:
`2026-11-25-surrogate-first-results.md`, `2026-11-25-ieee118-topology-results.md`, `2026-11-26-hybrid-physics-tdl.md`,
`2026-11-25-reconfig-results.md`, `2026-11-27-changing-lines.md` (all in `~/topodeep/docs/research/`). chip-tdl:

```
.venv/bin/python -m chiptdl.dataset --workers 3
.venv/bin/python -W ignore -m chiptdl.train --epochs 150 --seeds 5
.venv/bin/python -W ignore -m chiptdl.train --epochs 150 --seeds 5 --drop-loc --tag _droploc
.venv/bin/python -W ignore -m chiptdl.train3d --epochs 150 --seeds 5 --head share
.venv/bin/python -m chiptdl.stats r1 --gap ccnn:hgnn --gap hgnn:mlp --gap tilenet:hgnn --draws 1000
.venv/bin/python -m chiptdl.stats r1_droploc --gap ccnn:hgnn --gap tilenet:hgnn --draws 1000
.venv/bin/python -m chiptdl.stats r2_share --gap ccnn3d:hgnn --gap flat3d:hgnn --gap ccnn2d:hgnn --gap ccnn3d:flat3d --gap hgnn:mlp --draws 1000
```
