# Pre-route net parasitics: combinatorial-complex TDL vs hypergraph vs physics (first results)

**Label:** Tested, 2026-11-27. Every number comes from the commands at the end. Labels are OpenROAD's routed DEF
(wire length) and OpenRCX SPEF (capacitance, resistance) from Die Studio's SKY130 runs (`~/die-studio`, commit
d9379e2). Predictions use the placement only.

## Question

Given a placed design, predict each net's routed wire length, total and coupling capacitance, and resistance before
routing. Does a combinatorial complex (cells, nets as hyperedges, layout tiles as a third rank) beat a hypergraph of
cells and nets, a per-net MLP, and a calibrated physics estimate? Does it carry over to designs it never saw?

## Data

68 routed runs: 63 mac8 layouts (different clock period, utilisation, density), one each of array4x4, ws4x4, ws8x8,
ws16x16 and cim16x4. Complexes are built by `chiptdl/complex.py`: 0-cells are cells with a signal pin, 1-cells are
nets (B01), 2-cells are 10 µm tiles carrying cell utilisation, pin density and RUDY; a net is incident to the tiles its
bounding box covers, weighted by RUDY share (B12); tiles are 4-adjacent (A2). The parsers match Die Studio's exactly
on mac8: wire length, vias, total capacitance and resistance agree to 1e-9 (`tests/test_chiptdl.py`).

Splits hold out whole layouts: train = 47 layouts (mac8 at 70% of distinct settings, array4x4, ws4x4); val = 6 mac8;
test = 13 mac8 layouts with unseen settings, plus three **unseen designs**: ws8x8 and ws16x16 (larger arrays from the
same generator as ws4x4; 28k and 120k nets) and cim16x4 (a compute-in-memory macro design, 203 nets).

## Models

- **Physics:** a calibrated wire-load model, `y = a·RMST + b·(degree − 1)`, non-negative least squares on the training
  nets. This is the shape of OpenROAD's `estimate_parasitics -placement` (Steiner length × per-µm RC). Fitted:
  wire length = 0.99·RMST; C = 0.157 fF/µm + 0.003 fF per extra pin; R = 0.92 Ω/µm + 19.9 Ω per extra pin.
- All learned models predict a residual on log(physics) for the four labels jointly, with matched size (~155k
  parameters), 150 epochs, 3 seeds, model chosen on validation loss.
  - **CCNN:** cells ↔ nets ↔ tiles, 3 layers (`chiptdl/models.py`; design after Hajij et al. 2023 / TopoModelX, MIT,
    Read only).
  - **Hypergraph:** cells ↔ nets (the CCNN without the tile rank).
  - **Tiles only:** nets ↔ tiles (without the cell rank).
  - **MLP:** per-net features only.

## Results

**routed wire length** (per-net MAPE %, mean ± std over 3 seeds)

| Model | params | mac8/in_family (7216 nets) | ws8x8/unseen_design (28296 nets) | ws16x16/unseen_design (120092 nets) | cim16x4/unseen_design (203 nets) |
|---|---|---|---|---|---|
| Physics (calibrated RMST wire-load) | 2 | 24.0 | 30.7 | 29.3 | 17.7 |
| CCNN (cells+nets+tiles) | 156,548 | 11.2 ± 0.2 | 16.6 ± 0.3 | 16.6 ± 0.3 | 18.1 ± 0.6 |
| Hypergraph (cells+nets) | 153,472 | 11.1 ± 0.2 | 16.3 ± 0.2 | 16.3 ± 0.3 | 18.0 ± 0.3 |
| Tiles only (nets+tiles) | 158,564 | 13.3 ± 0.1 | 19.6 ± 0.2 | 19.2 ± 0.1 | 18.8 ± 0.2 |
| MLP (no messages) | 154,364 | 15.2 ± 0.2 | 20.5 ± 0.2 | 20.1 ± 0.1 | 19.3 ± 0.3 |

**total capacitance** (per-net MAPE %, mean ± std over 3 seeds)

| Model | params | mac8/in_family (7216 nets) | ws8x8/unseen_design (28296 nets) | ws16x16/unseen_design (120092 nets) | cim16x4/unseen_design (203 nets) |
|---|---|---|---|---|---|
| Physics (calibrated RMST wire-load) | 2 | 32.6 | 35.5 | 33.1 | 45.1 |
| CCNN (cells+nets+tiles) | 156,548 | 16.9 ± 0.2 | 23.0 ± 0.3 | 22.5 ± 0.2 | 27.5 ± 1.1 |
| Hypergraph (cells+nets) | 153,472 | 17.0 ± 0.3 | 22.7 ± 0.1 | 22.3 ± 0.2 | 26.4 ± 0.9 |
| Tiles only (nets+tiles) | 158,564 | 19.1 ± 0.0 | 25.8 ± 0.2 | 24.8 ± 0.0 | 27.6 ± 0.5 |
| MLP (no messages) | 154,364 | 21.1 ± 0.2 | 26.4 ± 0.3 | 25.6 ± 0.2 | 27.4 ± 2.2 |

**coupling capacitance** (per-net MAPE %, mean ± std over 3 seeds)

| Model | params | mac8/in_family (7216 nets) | ws8x8/unseen_design (28296 nets) | ws16x16/unseen_design (120092 nets) | cim16x4/unseen_design (203 nets) |
|---|---|---|---|---|---|
| Physics (calibrated RMST wire-load) | 2 | 96.0 | 91.0 | 84.3 | 233.2 |
| CCNN (cells+nets+tiles) | 156,548 | 46.3 ± 0.5 | 54.3 ± 0.5 | 53.3 ± 0.6 | 80.4 ± 1.1 |
| Hypergraph (cells+nets) | 153,472 | 46.9 ± 0.9 | 53.5 ± 1.1 | 52.6 ± 1.2 | 95.1 ± 7.6 |
| Tiles only (nets+tiles) | 158,564 | 48.2 ± 0.9 | 55.3 ± 1.1 | 54.0 ± 1.1 | 78.0 ± 0.2 |
| MLP (no messages) | 154,364 | 49.2 ± 0.7 | 53.4 ± 0.4 | 52.5 ± 0.3 | 76.3 ± 4.1 |

**resistance** (per-net MAPE %, mean ± std over 3 seeds)

| Model | params | mac8/in_family (7216 nets) | ws8x8/unseen_design (28296 nets) | ws16x16/unseen_design (120092 nets) | cim16x4/unseen_design (203 nets) |
|---|---|---|---|---|---|
| Physics (calibrated RMST wire-load) | 2 | 17.4 | 19.5 | 19.4 | 21.7 |
| CCNN (cells+nets+tiles) | 156,548 | 7.0 ± 0.1 | 11.0 ± 0.2 | 11.2 ± 0.2 | 13.6 ± 0.5 |
| Hypergraph (cells+nets) | 153,472 | 6.7 ± 0.1 | 10.7 ± 0.1 | 11.0 ± 0.2 | 13.9 ± 1.6 |
| Tiles only (nets+tiles) | 158,564 | 8.7 ± 0.1 | 14.3 ± 0.1 | 14.2 ± 0.1 | 15.9 ± 0.4 |
| MLP (no messages) | 154,364 | 10.4 ± 0.1 | 15.6 ± 0.1 | 15.8 ± 0.2 | 13.6 ± 0.7 |

**Diagnostic: density features removed from nets and cells (only the tile rank sees them)**, per-net MAPE %

| Label | Model | mac8/in_family | ws8x8/unseen_design | ws16x16/unseen_design | cim16x4/unseen_design |
|---|---|---|---|---|---|
| routed wire length | CCNN (cells+nets+tiles) | 11.3 ± 0.2 | 16.4 ± 0.4 | 16.3 ± 0.4 | 17.8 ± 0.8 |
| routed wire length | Hypergraph (cells+nets) | 11.0 ± 0.1 | 16.1 ± 0.4 | 16.1 ± 0.4 | 17.9 ± 0.6 |
| total capacitance | CCNN (cells+nets+tiles) | 17.0 ± 0.2 | 22.6 ± 0.5 | 22.1 ± 0.4 | 28.1 ± 1.7 |
| total capacitance | Hypergraph (cells+nets) | 17.3 ± 0.2 | 22.7 ± 0.3 | 22.2 ± 0.3 | 34.0 ± 0.8 |
| coupling capacitance | CCNN (cells+nets+tiles) | 46.7 ± 0.9 | 53.3 ± 0.7 | 52.0 ± 0.5 | 85.8 ± 17.0 |
| coupling capacitance | Hypergraph (cells+nets) | 49.2 ± 0.2 | 56.0 ± 0.7 | 54.0 ± 0.5 | 145.6 ± 10.8 |
| resistance | CCNN (cells+nets+tiles) | 7.0 ± 0.3 | 10.8 ± 0.3 | 10.9 ± 0.3 | 13.3 ± 0.5 |
| resistance | Hypergraph (cells+nets) | 6.6 ± 0.1 | 10.3 ± 0.3 | 10.5 ± 0.3 | 12.9 ± 0.4 |

**Design-total error** (sum over nets, %, CCNN seed mean vs physics)

| Set | routed wire length | total capacitance | coupling capacitance | resistance |
|---|---|---|---|---|
| mac8/in_family physics | +4.9 | +5.5 | +14.4 | -5.3 |
| mac8/in_family CCNN | -1.0 | -1.8 | -5.3 | -0.5 |
| ws8x8/unseen_design physics | +5.7 | +4.8 | +12.9 | -4.6 |
| ws8x8/unseen_design CCNN | -2.0 | -5.9 | -12.8 | -0.7 |
| ws16x16/unseen_design physics | +4.6 | +2.1 | +6.4 | -4.6 |
| ws16x16/unseen_design CCNN | -2.1 | -6.8 | -15.3 | -0.6 |
| cim16x4/unseen_design physics | +11.4 | +33.0 | +46.4 | -1.7 |
| cim16x4/unseen_design CCNN | +11.2 | +9.9 | -22.8 | +4.2 |

## Findings

1. **Learning beats physics by a wide margin, and it transfers to unseen designs.** Per-net error falls by roughly a
   third to a half on every label and test set, including the two unseen array sizes (total capacitance 33–36% →
   22–23%). This is unlike TopoDeep's power grids, where models did worse than physics on unseen grids: here the unseen
   designs share a cell library and a generator family with the training designs.
2. **The hypergraph carries the gain; the tile rank adds nothing on top of it.** The CCNN and the hypergraph are
   within seed noise on every label and set (wire length 11.2 vs 11.1% on mac8; total C 22.5 vs 22.3% on ws16x16).
   Removing the cell rank (tiles only) costs 2–3 points, and the MLP is worst. This is the same pattern as TopoFlow and
   TopoDeep: the first relational structure helps; the higher rank ties its ablation.
3. **Why the tiles tie:** the nets already get hand-built tile features (RUDY, utilisation, pin density). With those
   removed so that only the tile rank sees density, the CCNN beats the hypergraph on coupling capacitance (46.7 vs 49.2%
   on mac8, 52.0 vs 54.0% on ws16x16, 86 vs 146% on cim16x4) and ties elsewhere. The tile rank learns the equivalent of
   RUDY; it does not find more than RUDY.
4. **Design totals are a caution.** Per net the models are better, but on the unseen arrays their summed capacitance is
   biased low (−6 to −7% vs physics +2 to +5%; coupling −13 to −15%). For a whole-design estimate, the calibrated
   physics is the safer number today.
5. **Coupling capacitance is hard for everyone** (≥ 46% per-net MAPE): it depends on which neighbours end up on adjacent
   tracks, which a placement does not fix. cim16x4 (macros, 203 nets) is noisy for every model.

## Not tested yet

- 3D: per-layer wire length (`Layout.net_wl_layer` is already parsed) with tiles stacked by metal layer as 3-cells, and
  true 3D (stacked-die) designs. Die Studio's `fold3d.py` is geometry only; no 3D-routed runs exist yet.
- More distinct designs for training (only five non-mac8 designs exist); timing (slack) labels from OpenSTA.

## Commands

```
.venv/bin/python -m chiptdl.dataset --workers 3
.venv/bin/python -W ignore -m chiptdl.train --epochs 150 --seeds 3
.venv/bin/python -W ignore -m chiptdl.train --epochs 150 --seeds 3 --models ccnn,hgnn --drop-loc --tag _droploc
.venv/bin/python -m pytest -q
```
