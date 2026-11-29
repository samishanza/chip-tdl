"""v2 claims (docs/research/2026-11-29-v2-replication-preregistration.md): fixed sequence C1-C5 on option B; option A
reported in full as secondary, with no claims.

    .venv/bin/python -m chiptdl.v2_stats [--draws 2000]     # data/v2/claims_B.json, data/v2/secondary_A.json

Metrics follow pdn_stats.per_item. A unit's value is a ratio of sums over its branches/nodes (x100 for MAE), and a
set of units pools them (ratio of sums), as in P2. A model's value is the mean over seeds. In-family units are
layouts, and families are designs; the held-out designs (one layout each) use 20 um blocks.
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu

from chiptdl import pdn_stats as ps, v2

ROOT = Path(__file__).resolve().parents[1]
V2 = v2.V2
MODELS = ("node", "node_pe", "cell", "cell_scr")
FIXED = ("strap_base", "zero")
METRICS = ("cur_nmae_pct", "cur_top10_f1", "drop_nmae_pct", "hot_top10_f1")
KS = (0, 1, 2, 3, 4)
MEI = {"C1": {"cur_nmae_pct": -0.25}, "C2": {"cur_nmae_pct": -0.15, "cur_top10_f1": 0.02},
       "C3": {"cur_nmae_pct": -0.15, "cur_top10_f1": 0.02}, "C4": {"cur_nmae_pct": -0.25},
       "C5": {"cur_nmae_pct": -0.15, "cur_top10_f1": 0.02}}
SIGNS = np.array(list(itertools.product((1.0, -1.0), repeat=10)))  # 1024 sign vectors for 10 seeds


def _pred(opt, model, seed):
    d = V2 / f"opt{opt}/preds"
    return np.load(d / f"{model}_s{seed}.npz")


def _fixed(model, key):
    z = np.load(ps.CX / f"{key}.npz")
    itot = float(z["inj"].sum())
    if model == "zero":
        return np.zeros(len(z["nodes"]))
    return np.load(ps.ROOT / f"data/pdn_base/{key}.npz")["base"] / itot


def collect(opt, seeds):
    """{set: {k: {model: array (seeds, units, 2, metrics)}}} of (num, den) sums per unit."""
    _, _, tests = v2.sets(opt)
    preds = {m: [_pred(opt, m, s) for s in seeds] for m in MODELS}
    out = {}
    for s, runs in tests.items():
        blocks = len(runs) == 1
        out[s] = {}
        for k in KS:
            keys = [f"{r}_k{k}" for r in runs]
            acc = {m: [] for m in MODELS + FIXED}
            geo = {}
            for key in keys:
                geo[key] = ps._geom(key)
                z = np.load(ps.CX / f"{key}.npz")
                truth = z["drop"] / float(z["inj"].sum())
                gm = geo[key]
                nb = int(max(gm["nblk"].max(), gm["eblk"].max()) + 1)

                def sums(pred):
                    it = ps.per_item(pred, truth, gm)
                    if blocks:
                        return np.array([[np.bincount(it[n][2], it[n][0], nb), np.bincount(it[n][2], it[n][1], nb)]
                                         for n in METRICS])  # (metrics, 2, blocks)
                    return np.array([[it[n][0].sum(), it[n][1].sum()] for n in METRICS])[..., None]
                for m in MODELS:
                    acc[m].append([sums(p[key]) for p in preds[m]])
                for m in FIXED:
                    acc[m].append([sums(_fixed(m, key))])
            res = {}
            for m, v in acc.items():
                a = np.concatenate([np.array(x) for x in v], axis=-1)  # (seeds, metrics, 2, units)
                res[m] = np.moveaxis(a, -1, 1)  # (seeds, units, metrics, 2)
            out[s][k] = res
    return out


def _val(a, units, seeds, mi):
    """Mean over seeds of the pooled ratio over units."""
    num = a[:, units, mi, 0].sum(1)
    den = np.maximum(a[:, units, mi, 1].sum(1), 1e-12)
    r = (num / den)[seeds % a.shape[0]]
    return r * (1.0 if "f1" in METRICS[mi] else 100.0)


def gap_per_seed(data, sets_, k, a, b, mi, unit_idx=None):
    """Per-seed gap, macro-averaged over the given sets (families)."""
    g = []
    for s in sets_:
        A, B = data[s][k][a], data[s][k][b]
        u = np.arange(A.shape[1]) if unit_idx is None else unit_idx[s]
        n = max(A.shape[0], B.shape[0])
        g.append(_val(A, u, np.arange(n), mi) - _val(B, u, np.arange(n), mi))
    return np.mean(g, 0)


def signflip(d, lower):
    t = (SIGNS[:, : len(d)] * d).mean(1)
    obs = d.mean()
    return float(np.mean(t <= obs + 1e-15) if lower else np.mean(t >= obs - 1e-15))


def boot(data, sets_, k, a, b, mi, draws, rng, cluster=True):
    n_seed = max(data[sets_[0]][k][a].shape[0], data[sets_[0]][k][b].shape[0])
    out = np.empty(draws)
    for i in range(draws):
        fam = rng.choice(len(sets_), len(sets_)) if cluster else np.arange(len(sets_))
        ss = rng.integers(0, n_seed, n_seed)
        g = []
        for f in fam:
            s = sets_[f]
            A, B = data[s][k][a], data[s][k][b]
            u = rng.integers(0, A.shape[1], A.shape[1])
            g.append(_val(A, u, ss, mi).mean() - _val(B, u, ss, mi).mean())
        out[i] = np.mean(g)
    return out


def test(data, sets_, k, a, b, metric, draws, seed=0):
    mi = METRICS.index(metric)
    lower = "f1" not in metric  # MAE: A better if gap < 0
    d = gap_per_seed(data, sets_, k, a, b, mi)
    rng = np.random.default_rng(seed)
    bc = boot(data, sets_, k, a, b, mi, draws, rng, cluster=True)
    bs = boot(data, sets_, k, a, b, mi, draws, rng, cluster=False)
    bound = float(np.percentile(bc, 95 if lower else 5))
    res = {"gap": round(float(d.mean()), 4), "per_seed": [round(float(x), 4) for x in d],
           "signflip_p": signflip(d, lower), "bound_95_one_sided": round(bound, 4),
           "ci95_cluster": [round(float(x), 4) for x in np.percentile(bc, [2.5, 97.5])],
           "ci95_stratified": [round(float(x), 4) for x in np.percentile(bs, [2.5, 97.5])],
           "excludes_0": bool(bound < 0 if lower else bound > 0)}
    # sensitivity: exact unpaired Mann-Whitney over seeds (models with seeds only)
    if a in MODELS and b in MODELS:
        va = np.mean([_val(data[s][k][a], np.arange(data[s][k][a].shape[1]), np.arange(10), mi) for s in sets_], 0)
        vb = np.mean([_val(data[s][k][b], np.arange(data[s][k][b].shape[1]), np.arange(10), mi) for s in sets_], 0)
        res["mwu_p"] = float(mannwhitneyu(va, vb, alternative="less" if lower else "greater", method="exact").pvalue)
    if len(sets_) > 1:  # per family and the worst family
        fam = {s: test(data, [s], k, a, b, metric, draws, seed) for s in sets_}
        res["per_family"] = {s: {x: v[x] for x in ("gap", "ci95_stratified", "excludes_0", "signflip_p")}
                             for s, v in fam.items()}
        worst = max(fam, key=lambda s: fam[s]["gap"] if lower else -fam[s]["gap"])
        res["worst_family"] = worst
        res["holds_in_every_family"] = all(v["excludes_0"] for v in fam.values())
    return res


def judge(claim, parts):
    """parts: list of (label, metric, test result). Pass = sign-flip p < 0.05, bound excludes 0, MEI met, for all."""
    ok, below = True, False
    for _, metric, r in parts:
        mei = MEI[claim][metric]
        sig = r["signflip_p"] < 0.05 and r["excludes_0"]
        size = r["gap"] <= mei if mei < 0 else r["gap"] >= mei
        r["significant"], r["meets_mei"], r["mei"] = sig, size, mei
        ok &= sig and size
        below |= sig and not size
    return "supported" if ok else ("significant, below minimum effect" if below and all(
        r["significant"] for _, _, r in parts) else "not supported")


def claims(data, draws):
    fam = ["mac8/in_family"]
    spec = [("C1", [(fam, "cell", "strap_base", "cur_nmae_pct")]),
            ("C2", [(fam, "cell", "node_pe", "cur_nmae_pct"), (fam, "cell", "node_pe", "cur_top10_f1")]),
            ("C3", [(fam, "cell", "cell_scr", "cur_nmae_pct"), (fam, "cell", "cell_scr", "cur_top10_f1")]),
            ("C4", [([f"{d}/unseen_design"], "cell", "strap_base", "cur_nmae_pct") for d in ("ws8x8", "ws16x16")]),
            ("C5", [([f"{d}/unseen_design"], "cell", "node_pe", m) for d in ("cim16x4", "ws8x8", "ws16x16")
                    for m in ("cur_nmae_pct", "cur_top10_f1")])]
    out, open_ = {}, True
    for c, items in spec:
        parts = [(f"{s[0]} {a}-{b}", m, test(data, s, 0, a, b, m, draws)) for s, a, b, m in items]
        verdict = judge(c, parts)
        out[c] = {"tested": open_, "verdict": verdict if open_ else f"not tested (sequence stopped); would be: {verdict}",
                  "parts": [{"what": lab, "metric": m, **r} for lab, m, r in parts]}
        open_ &= verdict == "supported"
    return out


def descriptive(data, draws, opt):
    """Every set x k: model values and the standard gaps (stratified CI), plus the scramble share."""
    out = {}
    pairs = [("cell", "strap_base"), ("node", "strap_base"), ("cell", "zero"), ("cell", "node_pe"),
             ("cell", "cell_scr"), ("cell", "node"), ("node_pe", "node")]
    for s in data:
        for k in KS:
            r = {"models": {}, "gaps": {}}
            for m, a in data[s][k].items():
                r["models"][m] = {n: round(float(_val(a, np.arange(a.shape[1]), np.arange(a.shape[0]), i).mean()), 4)
                                  for i, n in enumerate(METRICS)}
            for a, b in pairs:
                for n in ("cur_nmae_pct", "cur_top10_f1"):
                    t = test(data, [s], k, a, b, n, draws)
                    r["gaps"][f"{a}-{b}|{n}"] = {x: t[x] for x in ("gap", "ci95_stratified", "signflip_p")}
            g1 = r["models"]["cell"]["cur_nmae_pct"] - r["models"]["node_pe"]["cur_nmae_pct"]
            g2 = r["models"]["cell_scr"]["cur_nmae_pct"] - r["models"]["node_pe"]["cur_nmae_pct"]
            r["scramble_share"] = round(g2 / g1, 4) if abs(g1) > 1e-9 else None
            out[f"{s}|k{k}"] = r
    if opt == "A":  # family-level summary across the four in-family designs (secondary)
        fams = sorted(s for s in data if s.endswith("/in_family"))
        out["families"] = {f"{a}-{b}|{n}": test(data, fams, 0, a, b, n, draws)
                           for a, b in (("cell", "strap_base"), ("cell", "node_pe"), ("cell", "cell_scr"))
                           for n in ("cur_nmae_pct", "cur_top10_f1")}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--desc-draws", type=int, default=1000)
    a = ap.parse_args()
    seeds = range(10)
    dB = collect("B", seeds)
    resB = {"draws": a.draws, "claims": claims(dB, a.draws), "descriptive": descriptive(dB, a.desc_draws, "B")}
    (V2 / "claims_B.json").write_text(json.dumps(resB, indent=1))
    for c, v in resB["claims"].items():
        print(c, v["verdict"])
        for p in v["parts"]:
            print(f"   {p['what']:40s} {p['metric']:14s} gap {p['gap']:+.4f} signflip p {p['signflip_p']:.4f} "
                  f"bound {p['bound_95_one_sided']:+.4f} MEI {p['mei']:+.2f}")
    dA = collect("A", seeds)
    (V2 / "secondary_A.json").write_text(json.dumps({"draws": a.desc_draws, "note": "secondary, no claims",
                                                       "descriptive": descriptive(dA, a.desc_draws, "A")}, indent=1))


if __name__ == "__main__":
    main()
