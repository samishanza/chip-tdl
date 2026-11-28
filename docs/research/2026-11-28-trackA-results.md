# Track A results: real per-net targets (A-H2, A-H3, A-H4)

Status: **A-H2 killed, A-H3 killed, A-H4 not tested** (it assumes a remaining gain to localise, and there is none).
The depth sweep (A2 audit) is still running and does not change these calls.

Δ = TDL − baseline, paired hierarchical bootstrap, 500 draws (seeds, then nets or layouts), 95% intervals. Negative
favours TDL. **Tested**. Commands:

    .venv/bin/python -W ignore -m chiptdl.stats r3_r1_shown  --gap tdl:hgnn --gap tdl:hgnn_pool ...   # data/ci_r3_r1_*.json
    .venv/bin/python -W ignore -m chiptdl.stats r3_r2_shown  --gap tdl3d:hgnn_pool3d --gap tdl3d:tdl3d_scr \
        --gap tdl3d:hgnn --gap tdl3d:gbdt --gap tdl:hgnn                                               # and r3_r2_hidden

## A-H2: tile and voxel levels carry information the hypergraph can't be given (killed)

The rule: TDL beats the **best** matched-information baseline on some real target, interval excluding 0, **and** the
scramble removes the gain.

Per-net targets, r1 (wirelength, R, total C, coupling C; RUDY shown and RUDY hidden):
- **ws8x8 and ws16x16:** gradient-boosted trees beat TDL on every target, in both settings, by +1.6 to +2.3 MAPE
  points. Plain hgnn also beats TDL on wirelength, R and total C. TDL beats hgnn_pool here, but only because pooling
  hurts transfer.
- **mac8 (in-family):** some matched baseline ties or beats TDL on every target.
- **cim16x4:** every comparison but one is a tie or a loss. The exception is R against GBDT (−3.7), and there plain
  hgnn and the other GNNs tie TDL.

Per-layer targets, r2 (layer-split error, upper-layer F1, via count):
- **One win against every matched baseline.** cim16x4 via count with RUDY shown: tdl3d 11.97% MAPE against
  hgnn_pool3d 12.87 (Δ −0.90 [−1.89, −0.00]), hgnn −1.42 and gbdt −7.19.
- **The scramble keeps that gain:** tdl3d − tdl3d_scr = −1.01 [−2.38, +0.30], a tie. With RUDY hidden, the win over
  hgnn_pool3d disappears (−0.51 [−2.47, +1.67]).
- **ws arrays:** plain hgnn beats tdl3d on layer error and vias (+0.3 to +1.1), and gbdt by +2.0 to +2.6.

So matched baselines tie or beat TDL on every real target except one, and there the scramble keeps the gain. Both
kill conditions hold.

## A-H3: coupling capacitance is the exception (killed)

Coupling-C MAPE with RUDY hidden (r1_hidden):

| set | TDL − hgnn | TDL − hgnn_pool | TDL − gbdt |
|---|---|---|---|
| mac8 (10 layouts) | −1.28 [−3.64, +0.45] tie | +0.16 [−0.59, +0.81] tie | −2.01 [−3.22, −1.05] |
| cim16x4 (203 nets) | −13.0 [−28.9, +1.3] tie | +13.1 [−5.4, +32.8] tie | +16.0 [−0.9, +32.8] tie |
| ws8x8 (28,296 nets) | +0.10 tie | −0.94 [−1.74, −0.07] | +2.10 [+1.44, +2.81] |
| ws16x16 (120,092 nets) | −0.06 tie | −1.07 [−1.95, −0.35] | +1.80 [+1.40, +2.25] |

- The earlier coupling win over the hypergraph is now a tie on every set. Against hypergraph + pooled native tile
  features it is a tie in-family.
- The only wins (ws arrays against hgnn_pool) come with a loss to GBDT on the same sets.
- Against the best matched baseline, Δ never favours TDL.

## A-H4: gain sits where interaction is strong (not tested)

A-H4 asks where a remaining gain over the best baseline is concentrated. A-H2 and A-H3 leave no such gain, so the
stratified-error analysis (A5) was not run. It can be run descriptively on request.

## What this means

- **Transfer to unseen designs:** with per-net targets on these SKY130 layouts, a gradient-boosted tree on hand
  features does best.
- **In-family:** the hypergraph with pooled tile features matches TDL.
- **Per-net targets can't separate the models:** none of these targets has a higher-order cause that a matched
  baseline can't also be given. That is why Track P moved to targets that live on cells.
