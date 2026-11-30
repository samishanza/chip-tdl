# v2 pre-registration: replicate P2-H1 and P2-H2 on all usable Actions runs

Status: **approved by the user 2026-11-29, with the decisions recorded below; fixed before any v2 label, model or
result.** A draft of the same date had Option A as the primary split and proposed −0.05 pp / +0.01 as the face
minimum effect. The user chose **Option B as confirmatory**, Option A as secondary with no claims, face minimum
effects of −0.15 pp and +0.02 F1, and FarmShare as the venue. Counts are **Tested**: read from the run folders by
`chiptdl.dataset.find_runs`, `pdn_dataset.locate` and `protocol.unit_hash`. Runtimes are estimates.

Code: `chiptdl/v2.py` (index, build, train, Slurm) and `chiptdl/v2_stats.py` (claims). Outputs go under `data/v2/`.

## Why

The run reader used only 113 of the 614 GitHub Actions runs (fixed 2026-11-29). v2 retrains the P2 models on every
usable run and re-asks P2-H1 and P2-H2 under the v2 statistical rules: 10 seeds, paired exact tests, a fixed claim
order, family-level uncertainty and minimum effects of interest. These rules come from Die Studio's
accelerator-v2 amendment of 2026-11-28 and the "re-power the studies" plan. P2-H3, Amendment 4 and Amendment 5
are not part of v2.

**Labels are P2's.** v2 replicates P2, so it uses P2's label pipeline unchanged, including the source model that
holds every top-layer VDD pin at 1.8 V. The pending source-model change (amendment log, 2026-11-29) applies to Die
Studio v2 and the strap-removal sets, not to this replication.

## The data

| | count |
|---|---|
| runs found | 614 |
| without die_extract power (skipped) | 4 (mac8 3, ws3x3 1) |
| unique (design, settings) units with PDN inputs | **549** |
| units never used by chip-tdl before | about 449 |
| largest number of repeat runs of one unit | 4 |

| design | units | in round 3 |
|---|---|---|
| mac8 | 328 | 62 |
| ws2x2 | 77 | 14 |
| ws3x3 | 84 | 16 |
| ws4x4 | 56 | 14 |
| array4x4, ws8x8, ws16x16, cim16x4 | 1 each | 1 each |

**The held-out designs are the same 3 layouts P2 tested.** Every new run comes from the four small training designs,
so ws8x8, ws16x16 and cim16x4 are still one layout each. v2 replicates P2 on **held-out settings of mac8** with many
layouts. On the held-out designs it re-tests the same layouts with more training data. That is not independent
evidence, and every C4/C5 result is labelled "re-test, same layouts".

**Rules for the data.**
- One run per unit: the first by run id. Whether the other repeats have an identical DEF (sha1) is reported.
- After labels are built, units whose layouts are identical (sha1 of grid nodes and injections) are grouped. If a
  group contains a training unit, its val/test members are dropped. Otherwise only the first val/test member is kept.
  Training members are kept.
- v2 has its own index (`data/v2/index.json`). Round-3 run ids and files are untouched. Label, complex and base files
  for a run id that already exists are reused, since the pipeline is deterministic.

## Splits

Unit roles come from Track P's stable hash: < 0.70 train, < 0.80 val, else test. The held-out designs are
whole-design tests.

**Option B (confirmatory): P2's roles exactly.**

| design | train | val | test |
|---|---|---|---|
| mac8 | 238 | 44 | 46 ("mac8/in_family") |
| ws2x2, ws3x3, ws4x4 | 77, 84, 56 | – | – |
| array4x4 | 1 | – | – |
| ws8x8, ws16x16, cim16x4 | – | – | 1 each (re-test, same layouts) |
| **total** | **456** (1.85 M nodes, 4.5× P2) | **44** | **49** |

**Option A (secondary, reported, no claims): the hash split for every small design.** Train 395, val 68, test 86. The
86 are mac8 46, ws2x2 12, ws3x3 14, ws4x4 11, plus the same 3 held-out designs. Option A gives four in-family families
(83 layouts) and estimates how the effects vary across families. No claim is tested on it.

**Families:**
- Option B: one, mac8.
- Option A: four, mac8, ws2x2, ws3x3 and ws4x4. If a ws design ends with fewer than 8 test units after deduplication,
  the ws designs merge into "ws-small".

**Fallbacks, fixed now:**
- If memory runs out, the graph cache moves to disk. This changes speed only.
- No seed, model or claim is dropped. If the run stops early, only the claims whose models all finished are
  evaluated, in sequence.

## Models and training: P2 frozen

- Models `node`, `node_pe`, `cell` and `cell_scr` (about 386k parameters each). Fixed baselines `zero` and
  `strap_base`.
- P2's settings, unchanged: lr 2e-3, L = 8, 40 epochs, AdamW (weight decay 1e-4), cosine schedule, gradient clip 1.0,
  P2 loss and inputs (`pdn_train.train_one` with `CFG = TRACK["p2"]`).
- **No tuning**, so tuning cannot leak family structure. Validation is used only to report validation loss; there is
  no early stopping.
- **10 seeds** (0–9) per model and option: 80 trained models. Synthetic cutouts k = 0–4, as in P2.
- **Saved for every model:**
  - weights (`state_dict`);
  - config JSON: kind, lr, L, epochs, seed, parameter count, option, sha1 of the train/val run lists, git commit,
    Python and package versions, host;
  - validation loss;
  - test predictions for every k.

**Environment.**
- Packages are pinned to the versions P2 ran with (`requirements-v2.lock`: torch 2.15.0, numpy 2.4.6, scipy 1.17.1).
  They are not upgraded until v2 is finished.
- FarmShare has Python 3.12.3 against P2's 3.11.18, and Linux x86-64 against macOS arm64. So the results cannot be
  bit-identical to P2.
- **Platform check.** P2's `cell` seed 0 is retrained on FarmShare with P2's data and splits. It is reported against
  P2's validation loss (0.1366) and saved predictions. It is reported, and does not gate the claims.

## Claims: a fixed sequence (Option B)

Each claim is tested at one-sided α = 0.05 only if every earlier claim was supported. The primary metric is
branch-current MAE (% of max |I|) at k = 0. F1 is the top-10% |I| branch F1.

| # | claim | gap and direction | minimum effect of interest |
|---|---|---|---|
| C1 | P2-H1 in-family: the residual beats the physics base | cell − strap_base < 0 (mac8/in_family) | −0.25 pp |
| C2 | P2-H2 in-family: faces beat a matched node model | cell − node_pe < 0 (MAE) **and** > 0 (F1) | −0.15 pp and +0.02 |
| C3 | P2-H2 in-family: the true complex beats its scramble | cell − cell_scr, same as C2 | −0.15 pp and +0.02 |
| C4 | P2-H1 at scale (re-test, same layouts) | cell − strap_base on ws8x8 **and** ws16x16 | −0.25 pp |
| C5 | P2-H2 on held-out designs (re-test, same layouts) | cell − node_pe on cim16x4, ws8x8 **and** ws16x16 | −0.15 pp and +0.02 |

**What each claim needs to pass.** All three must hold for each metric and design the claim names:
1. **Seed test.** A paired one-sided exact sign-flip permutation test over the 10 seeds gives p < 0.05. It is run on
   the per-seed gap (macro-averaged over families, or per design for C4/C5). The smallest possible p is 1/1024. For
   the fixed baselines, every seed of the model is paired with the same baseline value.
2. **Bootstrap bound.** The one-sided 95% bound of a cluster bootstrap excludes 0. The bootstrap resamples families,
   then layouts within them, then seeds, with 2,000 draws; with one family the first step is trivial. C4 and C5
   resample seeds, then 20 µm blocks, as in P2.
3. **Size.** The point estimate reaches the minimum effect.

A result that is significant but below the minimum effect is reported as "significant, below minimum effect", not as
support.

**Always reported, never gating:**
- per-family results and the worst family;
- an exact unpaired Mann-Whitney test over seeds and a stratified bootstrap (families fixed), both as sensitivity
  checks;
- k = 1–4 results;
- the cell − node gap;
- the scramble share: (cell_scr − node_pe) / (cell − node_pe);
- Option A, in full, labelled secondary.

**What would count against P2.**
- If C1 fails, the sequence stops, and P2-H1 does not replicate on held-out settings.
- If C2 or C3 fails, the face claim does not replicate with 4.5× the training data. That is reported as the headline.

## Runtime and disk (estimates)

| step | where | estimate |
|---|---|---|
| labels, complexes (k = 0–4), bases for about 449 new units | laptop (reads Die Studio runs), 3 workers | ~0.5 h, ~0.6 GB |
| copy code, lock and data to FarmShare | rsync | ~1.2 GB |
| training: 80 models + 1 platform check, a Slurm array of 2 CPUs and 8 GB each | FarmShare `normal` | ~30–45 min per task; ~1–3 h wall if about 20 tasks run at once |
| stats | laptop or FarmShare | ~0.5 h |

**Cost.** FarmShare only, no GitHub Actions. This assumes FarmShare's terms allow this research use, as for Die
Studio's flow runs.

## Addendum 2026-11-29: cim16x4 macro-current sensitivity (pre-registered; reported, never gating)

Written and committed before cim16x4's PSM export exists and before any cim16x4 label with macro current is
built. The confirmatory analysis above, C5 included, stands as pre-registered and is not re-judged by this analysis.

**Why.** The cim16x4 labels omitted the CIM macro's current: 0.111 of 0.355 mA, or 31% (amendment log, Amendment 8).
Amendment 9 adds the macro's met4 power pin to the label grid and draws the macro current there.

**Labels.** cim16x4 is rebuilt under Amendment 9 (`pdn.build(..., macro_pins=True)`) into a separate directory,
`data/v2/sens_cim16x4/`. Nothing in `data/pdn` or `data/v2` is overwritten. The complex (k = 0) is built with the
same code and face rule (`pdn_complex.faces`, same macro footprints) and the strap base with `pdn_base`.
- Checks, reported: the complex's β₁ with and without the pin pieces must be equal (the pin splits faces over the
  macro, which stay filled because the CIM obstructs only met1–met3). Also reported: KCL residual, worst-drop change and
  current total.
- **Validation first.** The rebuilt label is checked against cim16x4's PSM export with the 1% gate (reference in force
  when the export arrives). If it fails, the sensitivity is still computed and labelled "label failed validation".

**Models.** The saved Option B models, unchanged: cell, node_pe, cell_scr (10 seeds each,
`data/v2/optB/models`), and the fixed strap_base. No retraining.

**Metrics.** As in C5: branch-current MAE (% of the label's max |I|) and top-10% |I| branch F1, k = 0. They are scored
in two scopes:
- (a) **all branches, primary**: includes the pin pieces, so max |I| is the new label's.
- (b) **grid branches only**: pin pieces excluded, normalised by the grid's max |I|.

**Statistics.** The C5 rules, unchanged: paired one-sided exact sign-flip p over 10 seeds; one-sided 95% bound from a
bootstrap of seeds then 20 µm blocks, 2,000 draws; minimum effects −0.15 pp (MAE) and +0.02 (F1). Reported per
metric and scope:
- cell − node_pe (the C5 comparison);
- cell − cell_scr;
- cell − strap_base;
- each model's absolute MAE and F1, beside the original cim16x4 numbers.

**Reading, fixed now.**
- If cell − node_pe on cim16x4 meets all three C5 criteria in scope (a), C5's cim16x4 part is robust to the omitted
  current.
- If it does not, this is reported as "C5 on cim16x4 depends on the omitted macro current". C5's verdict is not
  revised without a new amendment.
- Scope (b) separates the label change from the new branch type, which no model saw in training.

**Code** (`scripts/v2_sens_cim16x4.py`) is written and tested before the export is scored. No score is computed before
the export has been validated.
