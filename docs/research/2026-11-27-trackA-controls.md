# Track A: positive and negative controls (A4) and the A-H1 verdict

Status: **Tested** (2026-11-27). Pre-registration: `2026-11-27-round3-preregistration.md`, A4 / A-H1.
Commands:
    .venv/bin/python -W ignore -m chiptdl.r3 controls --epochs 100 --seeds 5
    .venv/bin/python -W ignore -m chiptdl.stats r3_c{1,2,3}_hidden --gap tdl:hgnn --gap tdl:hgnn_pool --gap tdl:tdl_scr --gap tdl:mlp --draws 1000
Raw: data/results_r3_c*_hidden.json, data/ci_r3_c*_hidden.json (not committed). Aggregate features hidden.
Error: MAE x100 (lower is better), mean over 5 seeds; [95% paired hierarchical bootstrap]. Unit = layout for mac8
(10 test layouts), net for the single-layout unseen designs (a net-level interval says nothing about other designs).

## c1, tile competition (target defined by the tile level)

| set | tdl | hgnn | hgnn_pool | tdl_scr | Δ tdl−hgnn_pool |
|---|---|---|---|---|---|
| mac8 in-family | **6.47** | 19.74 | 7.79 | 15.38 | −1.32 [−1.77, −0.94] (−17%) |
| cim16x4 | **24.5** | 55.6 | 26.6 | 56.6 | −2.14 [−5.06, +0.81] tie |
| ws8x8 | 20.8 | 21.8 | 29.4 | **19.0** | −8.62 [−9.87, −7.38]; vs hgnn tie |
| ws16x16 | 41.6 | 31.6 | 55.4 | **27.6** | vs hgnn +10.0 [+7.8, +12.7] (TDL worse) |

## c2, hole shadow (target needs the lattice with a hole)

| set | tdl | hgnn | hgnn_pool | tdl_scr | Δ tdl−hgnn_pool |
|---|---|---|---|---|---|
| mac8 in-family | **5.43** | 10.67 | 6.38 | 10.17 | −0.96 [−1.78, −0.21] (−15%) |
| cim16x4 | 1.18 | 1.39 | **0.93** | 3.02 | +0.25 [−0.30, +1.05] tie |
| ws8x8 | 10.11 | 13.47 | **9.34** | 13.41 | +0.77 [+0.21, +1.34] (baseline better) |
| ws16x16 | 9.84 | 12.49 | **9.58** | 12.39 | +0.26 [−0.62, +1.01] tie |

## c3, own-pins negative control
Every model is near zero (≤ 0.2 x100 except cim16x4, ≤ 1.4). TDL is 0.02–0.04 worse than hgnn on the large sets,
significant only because n is ~10^5 nets; on cim16x4 all gaps vs hgnn_pool, scramble and mlp are ties.

## Verdict on A-H1 (pre-registered rule)
Supported needed: Δ vs the best matched-information baseline < 0, interval excluding 0, ≥ 20% relative, on c1 and
c2; tie on c3. Killed if: a tie on c1 or c2.

**A-H1 is killed as pre-registered.** c2 ties the best matched baseline on cim16x4 and ws16x16 and loses on ws8x8;
c1 ties on cim16x4; the in-family wins (−17%, −15%) miss the 20% bar.

What the controls do show:
- The implementation is not broken: TDL beats the plain hypergraph and its own degree-preserving scramble on c2 in
  every set and on c1 in-family and on cim16x4. It reads the tile level when the target lives there.
- But a hypergraph handed pooled tile features recovers almost all of it, even for targets *defined* on tiles. On
  these filled (b1 = 0, except cim16x4's one hole) lattices, the tile level is reconstructing a feature the
  baseline can simply be given.
- On ws16x16 c1, TDL loses to the plain hypergraph and to its scramble: the tile path does not transfer to a die
  larger than any training die (untested guess: tile coordinates / counts out of range).

Consequence (pre-registration): report; no Track B architecture work without the user. The real-target Track A
runs (A-H2 to A-H4) continue, since they are pre-registered and cheap.
