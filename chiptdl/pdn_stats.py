"""Track P intervals: paired hierarchical bootstrap (seeds, then units) for P-H1 and P-H2.

    .venv/bin/python -m chiptdl.pdn_stats [--draws 1000]      # writes data/ci_p_main.json

Units: layouts for mac8 in-family (several test layouts); 20 um spatial blocks for single-layout designs.
Metrics per test item (run, k):
  drop_nmae_pct  mean |d_hat - d| / max d x 100             (nodes)
  cur_nmae_pct   mean |I_hat - I| / max |I| x 100           (branches; I_hat from predicted drops by Ohm)
  cur_top10_f1   F1 of the top-10% |I| branches (EM proxy)
  hot_top10_f1   F1 of the top-10% drop nodes (hotspots)
Gaps are A - B; for MAE, negative = A better; for F1, positive = A better.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from chiptdl import pdn

ROOT = Path(__file__).resolve().parents[1]
TAG = ROOT / "data/preds/p_main"
OUTF = ROOT / "data/ci_p_main.json"
PAIRS = (("cell", "node_pe"), ("cell", "node"), ("cell", "cell_scr"), ("node_pe", "node"))
PAIRS_P2 = PAIRS + (("cell", "strap_base"), ("node", "strap_base"), ("cell", "zero"), ("node", "zero"),
                    ("strap_base", "zero"))
CX = ROOT / "data/pdn_cx"
BLOCK = 20.0
F1 = ("cur_top10_f1", "hot_top10_f1")


def _geom(key):
    z = np.load(CX / f"{key}.npz")
    p = pdn.PDN("", z["nodes"], z["edges"], z["g"], None, None, None, z["inj"], z["src"])
    B = pdn.incidence(p)
    itot = float(z["inj"].sum())
    lo = z["nodes"][:, 1:].min(0)
    nb = np.floor((z["nodes"][:, 1:] - lo) / BLOCK).astype(np.int64)
    mid = 0.5 * (z["nodes"][z["edges"][:, 0], 1:] + z["nodes"][z["edges"][:, 1], 1:])
    eb = np.floor((mid - lo) / BLOCK).astype(np.int64)
    w = int(max(nb[:, 0].max(), eb[:, 0].max()) + 1)
    return {"B": B, "g": z["g"], "cur": z["cur"] / itot, "nblk": nb[:, 0] + w * nb[:, 1], "eblk": eb[:, 0] + w * eb[:, 1]}


def _top(x, q=0.9):
    return x >= np.quantile(x, q)


def per_item(pred, truth, gm):
    """{metric: (num per node/branch, den per node/branch, block id per node/branch)}"""
    d, dh = truth, pred.astype(np.float64)
    md = max(d.max(), 1e-30)
    c, ch = gm["cur"], -gm["g"] * (gm["B"].T @ dh)
    mc = max(np.abs(c).max(), 1e-30)
    tc, pc_ = _top(np.abs(c)), _top(np.abs(ch))
    tn, pn = _top(d), _top(dh)
    return {"drop_nmae_pct": (np.abs(dh - d) / md, np.ones_like(d), gm["nblk"]),
            "cur_nmae_pct": (np.abs(ch - c) / mc, np.ones_like(c), gm["eblk"]),
            "cur_top10_f1": (2.0 * (tc & pc_), tc.astype(float) + pc_, gm["eblk"]),
            "hot_top10_f1": (2.0 * (tn & pn), tn.astype(float) + pn, gm["nblk"])}


def run(draws=1000, seed=0, blocks=False, keep_boot=False, sets=None):
    """blocks=True uses 20 um blocks as units even for multi-layout sets (blocks of all layouts pooled)."""
    sets = sets or json.loads((TAG / "sets.json").read_text())
    truth = dict(np.load(TAG / "truth.npz"))
    models = {}
    for f in sorted(TAG.glob("*_s*.npz")):
        kind, s = f.stem.rsplit("_s", 1)
        models.setdefault(kind, {})[int(s)] = dict(np.load(f))
    rng = np.random.default_rng(seed)
    out = {"draws": draws, "sets": {}}
    ks = sorted({int(k.rsplit("_k", 1)[1]) for k in truth})
    for s, runs in sets.items():
        for k in ks:
            keys = [f"{r}_k{k}" for r in runs]
            geo = {key: _geom(key) for key in keys}
            unit = "layout" if len(keys) > 1 and not blocks else f"{BLOCK:.0f}um_block"
            per = {}
            for kind, seeds in models.items():
                per[kind] = []
                for sd in sorted(seeds):
                    st = {}
                    for key in keys:
                        for name, (num, den, blk) in per_item(seeds[sd][key], truth[key], geo[key]).items():
                            st.setdefault(name, [[], []])
                            if unit == "layout":
                                st[name][0].append(num.sum()), st[name][1].append(den.sum())
                            else:  # blocks of every layout in the set, concatenated
                                m = int(max(geo[key]["nblk"].max(), geo[key]["eblk"].max()) + 1)
                                st[name][0] = np.concatenate([np.asarray(st[name][0], float), np.bincount(blk, num, m)])
                                st[name][1] = np.concatenate([np.asarray(st[name][1], float), np.bincount(blk, den, m)])
                    per[kind].append({n: (np.asarray(a), np.asarray(b)) for n, (a, b) in st.items()})
            ref = next(iter(per))
            n_units = len(per[ref][0]["drop_nmae_pct"][0])
            metrics = list(per[ref][0])
            du = [rng.integers(0, n_units, n_units) for _ in range(draws)]
            maxs = max(len(v) for v in per.values())
            ds = [rng.integers(0, maxs, maxs) for _ in range(draws)]

            def stat(kind, name, u, ss):
                v = []
                for si in ss:
                    a, b = per[kind][si][name]
                    r = a[u].sum() / max(b[u].sum(), 1e-12)
                    v.append(r if name in F1 else 100 * r)
                return float(np.mean(v))
            allu = np.arange(n_units)
            res = {"unit": unit, "units": n_units, "models": {}, "gaps": {}, "_boot": {}}
            for kind in per:
                res["models"][kind] = {}
                for name in metrics:
                    pt = stat(kind, name, allu, range(len(per[kind])))
                    bs = [stat(kind, name, du[i], ds[i] % len(per[kind])) for i in range(draws)]
                    res["models"][kind][name] = [round(pt, 4), round(float(np.percentile(bs, 2.5)), 4),
                                                 round(float(np.percentile(bs, 97.5)), 4)]
            for a, b in PAIRS:
                if a not in per or b not in per:
                    continue
                g = res["gaps"][f"{a}-{b}"] = {}
                for name in metrics:
                    pt = stat(a, name, allu, range(len(per[a]))) - stat(b, name, allu, range(len(per[b])))
                    bs = np.array([stat(a, name, du[i], ds[i] % len(per[a])) - stat(b, name, du[i], ds[i] % len(per[b]))
                                   for i in range(draws)])
                    lo, hi = np.percentile(bs, [2.5, 97.5])
                    better = "tie" if lo <= 0 <= hi else ("A better" if (hi < 0) != (name in F1) else "B better")
                    g[name] = [round(pt, 4), round(float(lo), 4), round(float(hi), 4), better]
                    res["_boot"][f"{a}-{b}|{name}"] = bs
            out["sets"][f"{s}|k{k}"] = res
    # P-H2: gap(k=4) - gap(k=0) per set, using each k's own bootstrap draws (independent resamples per k)
    ph2 = {}
    for s in sets:
        r0, r4 = out["sets"].get(f"{s}|k0"), out["sets"].get(f"{s}|k{max(ks)}")
        if not r0 or not r4:
            continue
        ph2[s] = {}
        for name in r0["models"]["cell"]:
            key = f"cell-node_pe|{name}"
            pts = [out["sets"][f"{s}|k{k}"]["gaps"]["cell-node_pe"][name][0] for k in ks]
            rho = float(np.corrcoef(np.argsort(np.argsort(ks)), np.argsort(np.argsort(pts)))[0, 1])
            diff = r4["_boot"][key] - r0["_boot"][key]
            lo, hi = np.percentile(diff, [2.5, 97.5])
            ph2[s][name] = {"gap_by_k": pts, "spearman": round(rho, 3),
                            "k4_minus_k0": [round(pts[-1] - pts[0], 4), round(float(lo), 4), round(float(hi), 4)]}
    out["P-H2"] = ph2
    for v in out["sets"].values():
        if not keep_boot:
            v.pop("_boot")
    if not keep_boot:
        OUTF.write_text(json.dumps(out, indent=1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--track", choices=["p", "p2"], default="p")
    a = ap.parse_args()
    global TAG, OUTF, PAIRS
    if a.track == "p2":
        TAG, OUTF, PAIRS = ROOT / "data/preds/p2_main", ROOT / "data/ci_p2_main.json", PAIRS_P2
    out = run(a.draws)
    for s, r in out["sets"].items():
        print(f"{s}  (unit = {r['unit']}, n = {r['units']})")
        for kind, ms in r["models"].items():
            print(f"  {kind:9s}", "  ".join(f"{n} {v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]" for n, v in ms.items()))
        for g, ms in r["gaps"].items():
            print(f"  gap {g:15s}", "  ".join(f"{n} {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}] {v[3]}" for n, v in ms.items()))
    print("P-H2", json.dumps(out["P-H2"], indent=1))


if __name__ == "__main__":
    main()
