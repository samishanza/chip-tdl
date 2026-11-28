# PDN label pipeline: exact IR drop and branch currents from die-studio runs

Status: **Tested** (2026-11-27). Code: `chiptdl/pdn.py`, `chiptdl/pdn_dataset.py`; tests `tests/test_pdn.py`.
Command:
    .venv/bin/python -W ignore -m chiptdl.pdn_dataset      # writes data/pdn/<run>.npz, data/pdn_index.json
Inputs (read-only, die-studio runs): routed `6_final.def` (VDD SPECIALNETS, VIAS, PINS, COMPONENTS), and
`die_extract/instance_power.txt` (OpenROAD `report_power -instances`, the flow's default activity, not the VCD).
Validation inputs: `die_extract.log` (PSM `analyze_power_grid -net VDD` IR report) and `heatmap_IRDrop.csv`.

## Model
- Nodes: wire endpoints, via landings, and cell taps on the met1 follow-pin rails. Branches: wire pieces and
  via-stack cuts. 
- Wire resistance: OpenROAD per-µm resistance from the PDK's `setRC.tcl` × the layer's default width (tech LEF).
  Via resistance: `setRC.tcl` per cut ÷ cut count (DEF ROWCOL).
- Currents: I = P / 1.8 V per instance, drawn at the nearest VDD rail under the cell centre. Hard-macro power is not
  attached (it has its own pins); it is recorded per run as `i_unattached_mA`.
- Sources: every node on the VDD pin's top-layer shapes (DEF PINS) is held at 1.8 V.
- Solve: exact sparse direct solve of G d = i. Branch currents I_e = g_e (v_u − v_v). KCL holds to solver precision,
  and KVL holds exactly because the currents come from potentials.

## Agreement with OpenROAD PSM (110 runs; 3 old mac8 runs have no die_extract and are skipped)

| check | result |
|---|---|
| worst-case drop, ours / PSM | median 1.013, range 0.874–1.182 |
| per-10 µm-tile max met1 drop vs PSM heatmap, Pearson r | median 0.989, min 0.929 (109 runs with a heatmap) |
| KCL residual (relative to total current) | ≤ 2e-15 |
| floating grid components | 0 |

Calibration, done before the full build on cim16x4, ws8x8 and one mac8 run: the LEF RPERSQ sheet resistances read
about 20% low on worst-case drop (ratio 0.795–0.809). OpenROAD's set_layer_rc values gave a ratio of 0.963–1.004.
Via resistance ×10 broke the agreement (ratio 1.8–3.9, r falls to 0.84–0.86), so the via values are not the
mismatch. PSM's own source and resistance model was not read from its code; the agreement is measured.

## What the labels look like
| design | nodes | branches | b1 of the 1-skeleton | worst drop (ours / PSM) | exact solve |
|---|---|---|---|---|---|
| mac8 (typical) | ~1,000 | ~1,000 | ~40 | 24–338 µV over all runs | ~0.002 s |
| cim16x4 | 2,188 | 2,423 | 236 | 108.4 / 108.0 µV | 0.002 s |
| ws8x8 | 58,961 | 63,888 | 4,928 | 146.6 / 147.0 µV | 0.06 s |
| ws16x16 | 252,729 | 274,628 | 21,900 | 178.5 / 173.0 µV | 0.30 s |

- **Drops are microvolts** (≤ 0.02% of VDD): small dies at default activity. The patterns are well defined, because
  the system is linear and they scale exactly with current. Absolute "violation" metrics would have no positives,
  so metrics must be relative (normalised MAE, top-k% hotspots).
- **The exact solve is fast**: 0.3 s at 250k nodes. Any accuracy claim must be set against the solve itself and
  against k-step preconditioned CG at matched wall time.
- **cim16x4 has a real hole, but only on the lower layers.** The met1–met3 grid is absent over the 140 × 141 µm
  CIM macro (0 of 507 / 651 / 651 nodes inside its footprint), while met4 and met5 straps cross it (25 nodes each).
  Whether the filled complex has b1 > 0 therefore depends on the face-filling rule; this must be fixed in the
  pre-registration, not chosen after results. The macro's own current (0.11 of 0.35 mA) is unattached in both our
  model and, judging by the matching worst drop, apparently in PSM's (Read from the agreement, not verified).
- The 1-skeleton cycle rank (b1 = E − V + b0) counts every mesh face. It is not the homology of the filled complex.
