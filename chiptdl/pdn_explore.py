"""Amendment 4 (exploratory, choices logged 2026-11-29 before any result): why the face gain shrinks with macros.

    .venv/bin/python -m chiptdl.pdn_explore regions     # E1 + E2 -> data/explore_a4.json
    .venv/bin/python -m chiptdl.pdn_explore warm        # E3      -> data/explore_a4_warm.json

Uses only the 12 macro runs and the saved P2-H3 predictions (data/preds/p2_macro, cell and node_pe, seeds 0-4).
Nothing is retrained. Current errors use Track P's normalisation (% of the layout's max |I|).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

from chiptdl import pdn, pdn_complex as pc, pdn_train as pt
from chiptdl.dataset import LEF, macro_lefs
from chiptdl.layout import read_lef

ROOT = Path(__file__).resolve().parents[1]
TAG = ROOT / "data/preds/p2_macro"
SEEDS = range(5)
RING, RAD = 10.0, 10.0
DIST_BINS = (0, 10, 20, 40, np.inf)
REGIONS = ("inside", "ring", "far")


def _runs():
    idx = {r["run"]: r for r in json.loads((ROOT / "data/macro_index.json").read_text())["runs"]}
    recs = [r for r in json.loads((ROOT / "data/macro_pdn_index.json").read_text())["runs"] if "skip" not in r]
    return [(idx[r["run"]], r["macros_n"]) for r in recs]


def _region(pts, rects):
    """0 inside any footprint, 1 within RING um outside, 2 farther. pts (N, 2)."""
    if not rects:
        return np.full(len(pts), 2)
    d = np.full(len(pts), np.inf)
    for x1, y1, x2, y2, _ in rects:
        dx = np.maximum(np.maximum(x1 - pts[:, 0], 0), pts[:, 0] - x2)
        dy = np.maximum(np.maximum(y1 - pts[:, 1], 0), pts[:, 1] - y2)
        dd = np.hypot(dx, dy)
        inside = (pts[:, 0] > x1) & (pts[:, 0] < x2) & (pts[:, 1] > y1) & (pts[:, 1] < y2)
        dd[inside] = -1
        d = np.minimum(d, dd)
    return np.where(d < 0, 0, np.where(d <= RING, 1, 2))


def _layout(r, macros):
    """Per-branch and per-node arrays for one layout (errors as fractions; x100 later)."""
    key = f"{r['run']}_k0"
    z = np.load(pt.CX / f"{key}.npz")
    meta = json.loads(str(z["meta"]))
    p = pt.load_pdn(r["run"])
    B = pdn.incidence(pdn.PDN("", z["nodes"], z["edges"], z["g"], None, None, None, z["inj"], z["src"]))
    itot = float(z["inj"].sum())
    cur = z["cur"] / itot
    mc = np.abs(cur).max()
    d, md = z["drop"] / itot, (z["drop"] / itot).max()

    def cerr(dh):
        return np.abs(-z["g"] * (B.T @ dh.astype(np.float64)) - cur) / mc

    base = np.load(pt.BASE / f"{key}.npz")["base"] / itot
    pred = {k: [np.load(TAG / f"{k}_s{s}.npz")[key] for s in SEEDS] for k in ("cell", "node_pe")}
    rects = pt.macro_rects(r, macros)
    cx = pc.faces(p, rects)
    assert int(cx.filled.sum()) == meta["F"], f"{key}: recomputed filled faces {int(cx.filled.sum())} != {meta['F']}"
    nodes = z["nodes"][:, 1:]
    mid = 0.5 * (nodes[z["edges"][:, 0]] + nodes[z["edges"][:, 1]])
    # E2 regularity
    tree = cKDTree(cx.face_cent)
    near = tree.query_ball_point(mid, RAD)
    filled, area = cx.filled, cx.face_area
    share = np.array([filled[n].mean() if n else np.nan for n in near])
    cv = np.array([area[n].std() / area[n].mean() if len(n) > 1 else np.nan for n in near])
    holes = cx.face_cent[~filled]
    dist = cKDTree(holes).query(mid)[0] if len(holes) else np.full(len(mid), np.inf)
    return {"key": key, "rects": rects, "mid": mid, "nodes": nodes,
            "base_c": cerr(base), "base_d": np.abs(base - d) / md,
            "cell_c": np.array([cerr(x) for x in pred["cell"]]), "npe_c": np.array([cerr(x) for x in pred["node_pe"]]),
            "share": share, "cv": cv, "dist": dist, "b1": meta["b1"]}


def _boot(units, f, draws=1000, seed=0):
    """units: list of per-unit dicts with seed-indexed arrays; f(units, seed_idx) -> value. Resample units, then seeds."""
    rng = np.random.default_rng(seed)
    pt_ = f(units, np.arange(len(SEEDS)))
    vals = []
    for _ in range(draws):
        u = [units[i] for i in rng.integers(0, len(units), len(units))]
        vals.append(f(u, rng.integers(0, len(SEEDS), len(SEEDS))))
    vals = np.array(vals, float)
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return [round(float(pt_), 4), round(float(lo), 4), round(float(hi), 4)]


def _strata(L, mask_fn):
    """One unit per layout: per-stratum means. mask_fn(L) -> {stratum: branch mask}."""
    out = {}
    for s, m in mask_fn(L).items():
        if m.sum() == 0:
            continue
        out[s] = {"n": int(m.sum()), "base": L["base_c"][m].mean(), "cell": L["cell_c"][:, m].mean(1),
                  "npe": L["npe_c"][:, m].mean(1)}
    return out


def _summ(units, strata_names, draws):
    res = {}
    for s in strata_names:
        us = [u[s] for u in units if s in u]
        if not us:
            continue

        def mean_of(field):
            return lambda uu, si: 100 * np.mean([x[field] if field == "base" else x[field][si].mean() for x in uu])
        gain = lambda uu, si: 100 * np.mean([(x["npe"][si] - x["cell"][si]).mean() for x in uu])
        rel = lambda uu, si: (np.mean([(x["npe"][si] - x["cell"][si]).mean() for x in uu])
                              / np.mean([x["base"] for x in uu]))
        res[s] = {"units": len(us), "branches": int(sum(x["n"] for x in us)),
                  "base_cur_pct": _boot(us, mean_of("base"), draws), "cell_cur_pct": _boot(us, mean_of("cell"), draws),
                  "node_pe_cur_pct": _boot(us, mean_of("npe"), draws), "gain_pct": _boot(us, gain, draws),
                  "rel_gain": _boot(us, rel, draws)}
    return res


def regions(draws=1000):
    macros = read_lef(LEF, *macro_lefs())
    runs = _runs()
    Ls = {}
    for r, m in runs:
        t = time.time()
        Ls[r["run"]] = (_layout(r, macros), m)
        print(f"{r['design']} m={m} b1={Ls[r['run']][0]['b1']} {time.time() - t:.1f}s", flush=True)
    out = {"draws": draws, "E1": {}, "E1_drop": {}, "E2": {}}
    # E1: regions per macro count; m = 0 uses the 9 macro layouts' footprints as overlays (one m=0 layout: all 3 identical)
    m0 = next(L for L, m in Ls.values() if m == 0)
    overlays = [L["rects"] for L, m in Ls.values() if m > 0]
    for c in (0, 1, 2, 4):
        if c == 0:
            units = [_strata(m0, lambda L, R=R: dict(zip(REGIONS, (_region(L["mid"], R) == i for i in range(3)))))
                     for R in overlays]
        else:
            units = [_strata(L, lambda L: dict(zip(REGIONS, (_region(L["mid"], L["rects"]) == i for i in range(3)))))
                     for L, m in Ls.values() if m == c]
        out["E1"][f"m{c}"] = _summ(units, REGIONS, draws)
        # node drop error of the base, by region
        dd = {}
        for reg_i, reg in enumerate(REGIONS):
            vals = []
            for L, R in ([(m0, R) for R in overlays] if c == 0 else [(L, L["rects"]) for L, m in Ls.values() if m == c]):
                msk = _region(L["nodes"], R) == reg_i
                if msk.any():
                    vals.append(100 * L["base_d"][msk].mean())
            dd[reg] = [round(float(np.mean(vals)), 4), len(vals)] if vals else None
        out["E1_drop"][f"m{c}"] = dd
    # E2: regularity bins, macro layouts (m > 0) and the m = 0 layout separately
    mac = [L for L, m in Ls.values() if m > 0]
    cvq = np.nanquantile(np.concatenate([L["cv"] for L, _ in Ls.values()]), [0.25, 0.5, 0.75])
    out["E2"]["cv_quartile_edges"] = [round(float(x), 4) for x in cvq]

    def share_bins(L):
        return {"share<1": L["share"] < 1, "share=1": L["share"] == 1}

    def dist_bins(L):
        b = {f"hole[{a},{c})": (L["dist"] >= a) & (L["dist"] < c) for a, c in zip(DIST_BINS[:-1], DIST_BINS[1:])
             if np.isfinite(c)}
        b["hole>=40"] = np.isfinite(L["dist"]) & (L["dist"] >= 40)
        b["no hole"] = ~np.isfinite(L["dist"])
        return b

    def cv_bins(L):
        q = np.digitize(L["cv"], cvq)
        return {f"cv_q{i + 1}": (q == i) & np.isfinite(L["cv"]) for i in range(4)}
    names = {"share": ["share<1", "share=1"],
             "dist": [f"hole[{a},{c})" for a, c in zip(DIST_BINS[:-2], DIST_BINS[1:-1])] + ["hole>=40", "no hole"],
             "cv": [f"cv_q{i + 1}" for i in range(4)]}
    for meas, fn in (("share", share_bins), ("dist", dist_bins), ("cv", cv_bins)):
        out["E2"][f"{meas}|macro"] = _summ([_strata(L, fn) for L in mac], names[meas], draws)
    out["E2"]["cv|m0"] = _summ([_strata(m0, cv_bins)], names["cv"], draws)
    # pooled Spearman of per-branch gain (mean of seeds) vs each measure
    sp_ = {}
    for grp, Lg in (("macro", mac), ("m0", [m0])):
        g = np.concatenate([(L["npe_c"] - L["cell_c"]).mean(0) for L in Lg])
        for meas in ("share", "cv", "dist"):
            x = np.concatenate([L[meas] for L in Lg])
            ok = np.isfinite(x)
            if ok.sum() > 10 and np.unique(x[ok]).size > 1:
                rho, pv = spearmanr(x[ok], g[ok])
                sp_[f"{grp}|{meas}"] = [round(float(rho), 4), float(pv), int(ok.sum())]
    out["E2"]["spearman_gain_vs"] = sp_
    # gain by base-error decile, inside/ring vs far (the matched-base-error check)
    allb = np.concatenate([L["base_c"] for L in mac])
    dq = np.quantile(allb, np.linspace(0.1, 0.9, 9))
    dec = {}
    for nm, sel in (("near(inside+ring)", lambda L: _region(L["mid"], L["rects"]) < 2),
                    ("far", lambda L: _region(L["mid"], L["rects"]) == 2)):
        rows = []
        for i in range(10):
            num = den = gs = n = 0.0
            for L in mac:
                msk = sel(L) & (np.digitize(L["base_c"], dq) == i)
                if msk.any():
                    gs += (L["npe_c"][:, msk] - L["cell_c"][:, msk]).mean(0).sum()
                    den += L["base_c"][msk].sum()
                    n += msk.sum()
            rows.append({"decile": i + 1, "branches": int(n), "gain_pct": round(100 * gs / n, 4) if n else None,
                         "rel_gain": round(gs / den, 4) if den else None})
        dec[nm] = rows
    out["E2"]["by_base_decile|macro"] = dec
    (ROOT / "data/explore_a4.json").write_text(json.dumps(out, indent=1))
    return out


def warm(reps=3):
    out = {"tol": 1e-8, "runs": []}
    for r, m in _runs():
        key = f"{r['run']}_k0"
        z = np.load(pt.CX / f"{key}.npz")
        p = pdn.PDN("", z["nodes"], z["edges"], z["g"], None, None, None, z["inj"], z["src"])
        B = pdn.incidence(p)
        f = ~p.src
        A = (B @ sp.diags(p.g) @ B.T).tocsr()[f][:, f].tocsr()
        b = p.inj[f]
        t = time.perf_counter()
        ex = spla.spsolve(A.tocsc(), b)
        t_exact = time.perf_counter() - t
        itot = float(p.inj.sum())
        dinv = 1 / A.diagonal()
        t = time.perf_counter()
        ilu = spla.spilu(A.tocsc(), drop_tol=1e-4, fill_factor=10)
        t_ilu = time.perf_counter() - t
        t = time.perf_counter()
        pdn_base_s = None
        from chiptdl import pdn_base
        zz = z
        pdn_base.strap_base(zz["nodes"], zz["edges"], zz["g"], zz["inj"], zz["src"], pdn_base.edge_kind(zz["ex"]))
        pdn_base_s = time.perf_counter() - t
        starts = {"zero": [np.zeros_like(b)], "strap_base": [np.load(pt.BASE / f"{key}.npz")["base"][f]],
                  "cell": [np.load(TAG / f"cell_s{s}.npz")[key].astype(np.float64)[f] * itot for s in SEEDS]}
        rec = {"run": r["run"], "design": r["design"], "macros": m, "free_nodes": int(f.sum()), "exact_s": t_exact,
               "ilu_setup_s": t_ilu, "strap_base_s": pdn_base_s, "starts": {}}
        nb = np.linalg.norm(b)
        for name, x0s in starts.items():
            for pname, M in (("jacobi", lambda v: dinv * v), ("ilu", ilu.solve)):
                its, ts, errs = [], [], []
                for x0 in x0s:
                    tt = []
                    for _ in range(reps):
                        t = time.perf_counter()
                        x, it = pt.pcg(A, b, x0, M)
                        tt.append(time.perf_counter() - t)
                    its.append(it), ts.append(float(np.median(tt)))
                    errs.append(float(np.abs(x - ex).max() / ex.max()))
                rec["starts"].setdefault(name, {})[pname] = {
                    "iters": int(np.median(its)), "iters_all": its, "cg_s": float(np.median(ts)),
                    "final_rel_err": max(errs)}
            x0 = x0s[0] if name != "cell" else None
            r0 = [float(np.linalg.norm(b - A @ v) / nb) for v in x0s]
            e0 = [float(np.abs(v - ex).mean() / ex.max() * 100) for v in x0s]
            rec["starts"][name]["init_rel_residual"] = float(np.median(r0))
            rec["starts"][name]["init_drop_nmae_pct"] = float(np.median(e0))
        out["runs"].append(rec)
        s = rec["starts"]
        print(f"{r['design']} m={m}: jacobi iters zero {s['zero']['jacobi']['iters']} base {s['strap_base']['jacobi']['iters']} "
              f"cell {s['cell']['jacobi']['iters']} | ilu {s['zero']['ilu']['iters']}/{s['strap_base']['ilu']['iters']}/"
              f"{s['cell']['ilu']['iters']}", flush=True)
    (ROOT / "data/explore_a4_warm.json").write_text(json.dumps(out, indent=1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["regions", "warm"])
    ap.add_argument("--draws", type=int, default=1000)
    a = ap.parse_args()
    if a.cmd == "regions":
        print(json.dumps(regions(a.draws), indent=1))
    else:
        warm()


if __name__ == "__main__":
    main()
