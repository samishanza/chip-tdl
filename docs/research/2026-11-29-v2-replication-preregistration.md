# v2 pre-registration (DRAFT, not approved, nothing run): replicate P2-H1 and P2-H2 on all usable Actions runs

Status: **draft for the user's review.** No index has been rebuilt, no label built and no model trained. The counts
below are **Tested** (read from the run folders by `chiptdl.dataset.find_runs`, `pdn_dataset.locate` and
`protocol.unit_hash`). The runtime and disk figures are **estimates** scaled from the P2 logs.

## Why

The run reader read only 113 of the 614 GitHub Actions runs (one per batch folder; fixed 2026-11-29). v2 retrains the
P2 models on every usable run and re-asks P2-H1 and P2-H2 under the v2 statistical rules: 10 seeds, paired exact tests,
a fixed claim order, family-level uncertainty and a minimum effect of interest. These are the rules from the
accelerator-v2 amendment and the "re-power the studies" plan (Die Studio `docs/research/2026-11-27-accelerator-v2-
preregistration.md`, amendment of 2026-11-28). P2-H3 and Amendment 4 are not part of v2.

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

**The main limit.** Every new run comes from the four small training designs. The held-out designs ws8x8, ws16x16
and cim16x4 are still one layout each, the same layouts P2 already tested. So v2 can replicate P2 on **held-out
settings with many layouts**. On the held-out designs, it can only re-test the same layouts with more training data;
that is not independent evidence.

**Rules for the data.**
- One run per unit: the first by run id. Repeats are checked for an identical layout (hash of nodes and currents)
  and reported.
- Cross-unit duplicates with identical layouts are dropped from val/test, and kept in train.
- v2 has its own index under `data/v2/`. Round-3 files and run ids are untouched.

## Splits

Unit roles come from Track P's stable hash: < 0.70 train, < 0.80 val, else test. The three held-out designs stay
whole-design tests.

**Option A (recommended): the hash split for every small design.**

| design | train | val | test |
|---|---|---|---|
| mac8 | 238 | 44 | 46 |
| ws2x2 | 55 | 10 | 12 |
| ws3x3 | 61 | 9 | 14 |
| ws4x4 | 40 | 5 | 11 |
| array4x4 | 1 | – | – |
| ws8x8, ws16x16, cim16x4 | – | – | 1 each |
| **total** | **395** | **68** | **86** |

- In-family test: 83 layouts across 4 families; 66 of the 86 test units have never been used before.
- Train nodes: 1.40 M, which is 3.4× P2.

**Option B: P2's roles, with only mac8 split.** Train 456 (1.85 M nodes, 4.5× P2), val 44, test 49 (mac8 46 plus the 3
held-out designs). That gives one family with many test layouts, and only 37 new test units. It keeps P2's training
mix exactly, but v2's family-level statistics then rest on mac8 alone.

**Families** for the statistics: mac8, ws2x2, ws3x3, ws4x4 (Option A).

**Fallback splits, fixed now:**
- If a ws design ends with fewer than 8 test units after deduplication, ws2x2–ws4x4 merge into one family, "ws-small".
- If memory runs out, the graph cache moves to disk. This changes speed only.
- No seed, model or claim is dropped to save time. If the run stops early, only the claims whose models finished are
  evaluated, in sequence.

## Models and training: P2 frozen

- Models `node`, `node_pe`, `cell` and `cell_scr` (about 386k parameters each). Fixed baselines `zero` and
  `strap_base`.
- P2's tuned settings, unchanged: lr 2e-3, L = 8, 40 epochs, AdamW, cosine schedule, P2 loss and inputs.
- **No tuning**, so tuning cannot leak family structure. This replaces the inner leave-one-family-out validation the
  v2 rules ask for when tuning happens. Validation is used only to report validation loss; there is no early stopping.
- **10 seeds** (0–9), synthetic cutouts k = 0–4 as in P2.

## Claims: a fixed sequence

Each claim is tested at one-sided α = 0.05 only if every earlier claim was supported. This controls the familywise
error rate. The primary metric is branch-current MAE (% of max |I|) at k = 0. F1 is the top-10% |I| branch F1.

| # | claim | gap and direction | minimum effect of interest |
|---|---|---|---|
| C1 | P2-H1 in-family: the residual beats the physics base | cell − strap_base < 0 | −0.25 pp |
| C2 | P2-H2 in-family: faces beat a matched node model | cell − node_pe < 0 (MAE) **and** > 0 (F1) | −0.05 pp, +0.01 |
| C3 | P2-H2 in-family: the true complex beats its scramble | cell − cell_scr, same as C2 | −0.05 pp, +0.01 |
| C4 | P2-H1 at scale (re-test, same layouts) | cell − strap_base on ws8x8 **and** ws16x16 | −0.25 pp |
| C5 | P2-H2 on held-out designs (re-test, same layouts) | cell − node_pe on cim16x4, ws8x8 **and** ws16x16 | −0.05 pp, +0.01 |

**What each claim needs to pass.** A claim passes only if all three hold:
1. **Seed test.** A paired one-sided exact sign-flip permutation test over the 10 seeds gives p < 0.05. The test is
   on the per-seed gap, macro-averaged over families; for C4 and C5 it is per design. The smallest possible p is
   1/1024.
2. **Bootstrap bound.** The one-sided 95% bound of a cluster bootstrap excludes 0. The bootstrap resamples families,
   then layouts within them, then seeds, with 2,000 draws. C4 and C5 use seeds, then 20 µm blocks, as in P2.
3. **Size.** The point estimate is at least as large as the minimum effect.

A result that is significant but below the minimum effect is reported as "significant, below minimum effect", not as
support.

**Always reported, never gating:**
- per-family results and the worst family;
- whether the claim holds in every family (worst-family bound excludes 0);
- an exact unpaired Mann-Whitney test over seeds, and a stratified bootstrap with families fixed, both as
  sensitivity checks;
- k = 1–4 results and the cell − node gap;
- the scramble share, i.e. how much of the cell − node_pe gain survives in cell_scr.

**What would count against P2.**
- If C1 fails, the sequence stops, and P2-H1 does not replicate on held-out settings.
- If C2 or C3 fails, the face claim of P2 does not replicate at scale. That is reported as the headline.

## Estimated runtime and disk (before running)

| step | Option A | Option B |
|---|---|---|
| PDN labels, complexes (k = 0–4) and strap bases for about 449 new units | ~0.5 h | ~0.5 h |
| training: 4 models × 10 seeds | ~16 h (~24 min per model-seed) | ~21 h (~32 min per model-seed) |
| stats (cluster bootstrap, sign-flip tests) | ~0.5 h | ~0.5 h |
| **total on the laptop** (one job, 2 threads) | **~17 h; plan for 17–30 h** | **~22 h; plan for 22–35 h** |
| new disk (labels + complexes + bases) | ~0.6 GB | ~0.6 GB |
| RAM for the training graph cache | ~2.5 GB | ~3.3 GB |

**How the training estimate was made.** P2's undisturbed per-seed times (node 325 s, node_pe about 520 s, cell 420 s,
cell_scr 411 s, about 1,680 s per seed for all four) are scaled by the training node count: 3.4× for Option A, 4.5×
for Option B. The upper bound allows for the 2–17× slowdowns P2 saw when jobs overlapped.

**Other venue.** FarmShare (Die Studio's route, $0) could run the 40 model-seeds in parallel in under an hour of wall
time. It needs the code and about 1 GB of data copied there; that is the user's call. Free disk now is 11 GB.

## Decisions for the user before anything runs

1. Approve this draft, or change it: Option A or B, the minimum effects, the claim order.
2. Choose where it runs: the laptop (about 17 h) or FarmShare.
