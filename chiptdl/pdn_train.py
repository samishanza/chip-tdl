"""Track P driver (Amendment 2): complexes, training, evaluation, PCG baselines.

    .venv/bin/python -m chiptdl.pdn_train prep              # data/pdn_cx/<run>_k<k>.npz, k = 0..4 synthetic cutouts
    .venv/bin/python -m chiptdl.pdn_train train [--epochs 40 --seeds 5]
    .venv/bin/python -m chiptdl.pdn_train pcg               # P-H3 on ws16x16
    .venv/bin/python -m chiptdl.pdn_stats                   # intervals

Implementation choices fixed before any result (recorded in the pre-registration's amendment log):
  - Tuning grid, the same for every model: lr {1e-3, 2e-3, 4e-3} x layers {4, 8}, chosen on the mac8 validation
    loss with seed 0. Hidden width is matched to `cell`'s parameter count at the same depth (within 3%).
  - Loss, the same for every model: rel-MSE(drop) + rel-MSE(branch current) + 0.1 rel-||G d - i||^2 on free nodes,
    per graph (rel = divided by the target's mean square).
  - Training graphs: train-split runs; each epoch draws one of the k = 0..4 cutout variants per run at random.
  - Test: mac8 in-family, ws8x8, ws16x16 and cim16x4, at k = 0 (P-H1) and k = 0..4 (P-H2).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch

from chiptdl import pdn, pdn_complex as pc
from chiptdl.runs import resolve
from chiptdl.models_v2 import n_params
from chiptdl.pdn_models import build
from chiptdl.protocol import splits

ROOT = Path(__file__).resolve().parents[1]
CX = ROOT / "data/pdn_cx"
KS = (0, 1, 2, 3, 4)
GRID = [(lr, L) for lr in (1e-3, 2e-3, 4e-3) for L in (4, 8)]
KINDS = ("node", "node_pe", "cell", "cell_scr")
BASE = ROOT / "data/pdn_base"
TRACK = {"p": {"tag": "p_main", "tuning": "p_tuning.json", "results": "results_p_main.json", "resid": False},
         "p2": {"tag": "p2_main", "tuning": "p2_tuning.json", "results": "results_p2_main.json", "resid": True}}
CFG = TRACK["p"]
torch.set_num_threads(2)


def _seed(*a):
    return int(hashlib.sha1("|".join(map(str, a)).encode()).hexdigest()[:8], 16)


def load_pdn(run):
    z = np.load(ROOT / f"data/pdn/{run}.npz")
    return pdn.PDN("VDD", z["nodes"], z["edges"], z["g"], z["kind"], z["length"], z["width"], z["inj"], z["src"],
                   z["drop"], z["cur"])


def macro_rects(r, macros):
    _, _, _, _, comps, _ = pdn.read_def_pdn(resolve(r["def"]))
    out = []
    for m, x, y, o in comps.values():
        if m in macros and macros[m].cls.upper().startswith("BLOCK"):
            w, h = (macros[m].h, macros[m].w) if o in ("E", "W", "FE", "FW") else (macros[m].w, macros[m].h)
            out.append((x, y, x + w, y + h, macros[m].obs_layers))
    return out


def prep_one(r, k, macros, rects_cache):
    out = CX / f"{r['run']}_k{k}.npz"
    if out.exists():
        return json.loads(str(np.load(out)["meta"]))
    p = load_pdn(r["run"])
    if r["run"] not in rects_cache:
        rects_cache[r["run"]] = macro_rects(r, macros)
    rects = list(rects_cache[r["run"]])
    removed = 0.0
    if k:
        cut = pc.random_rects(p, k, _seed(r["run"], k))
        p, removed = pc.cutout(p, cut)
        pdn.solve(p)
        rects += [(x1, y1, x2, y2, set(pc.LOWER)) for x1, y1, x2, y2 in cut]
    t = time.time()
    cx = pc.faces(p, rects)
    nx, ex, fx = pc.features(cx, pe=False)
    nxp, _, _ = pc.features(cx, pe=True)
    B2 = pc.B2(cx).tocoo()
    meta = {"run": r["run"], "design": r["design"], "k": k, "V": len(p.nodes), "E": len(p.edges), "F": int(B2.shape[1]),
            "b1_skel": cx.b1_skel, "planar_gap": cx.planar_gap, "lift_failed": cx.lift_failed, "b1": cx.b1,
            "removed_mA": 1e3 * removed, "i_total_mA": 1e3 * float(p.inj.sum()), "worst_uV": 1e6 * float(p.drop.max()),
            "b1b2": pc.check(cx), "prep_s": round(time.time() - t, 2)}
    CX.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, nodes=p.nodes, edges=p.edges, g=p.g, inj=p.inj, src=p.src, drop=p.drop, cur=p.cur,
                        nx=nx, nx_pe=nxp, ex=ex, fx=fx, b2r=B2.row, b2c=B2.col, b2v=B2.data, meta=json.dumps(meta))
    return meta


def _t(m):
    m = m.tocoo()
    return torch.sparse_coo_tensor(np.vstack([m.row, m.col]), m.data.astype(np.float32), m.shape).coalesce()


def graph(path, pe=False, scramble=None):
    z = np.load(path)
    V, E = len(z["nodes"]), len(z["edges"])
    e, g = z["edges"], z["g"]
    itot = max(float(z["inj"].sum()), 1e-30)
    W = sp.csr_matrix((np.concatenate([g, g]), (np.concatenate([e[:, 0], e[:, 1]]), np.concatenate([e[:, 1], e[:, 0]]))),
                      shape=(V, V))
    dw = np.asarray(W.sum(1)).ravel()
    A0 = sp.diags(dw ** -0.5) @ W @ sp.diags(dw ** -0.5)
    B1 = pdn.incidence(pdn.PDN("", z["nodes"], e, g, None, None, None, z["inj"], z["src"]))
    aB1 = abs(B1)
    dn = np.asarray(aB1.sum(1)).ravel()
    S_ne = sp.diags(np.maximum(dn, 1) ** -0.5) @ aB1 @ sp.diags(np.full(E, 2.0 ** -0.5))
    F = int(z["fx"].shape[0])
    rows = z["b2r"].copy()
    if scramble is not None and len(rows):
        rows = np.random.default_rng(scramble).permutation(rows)  # same face sizes and edge degrees, wrong edges
    aB2 = sp.csr_matrix((np.ones(len(rows)), (rows, z["b2c"])), shape=(E, F))
    de, df = np.asarray(aB2.sum(1)).ravel(), np.asarray(aB2.sum(0)).ravel()
    S_ef = sp.diags(np.maximum(de, 1) ** -0.5) @ aB2 @ sp.diags(np.maximum(df, 1) ** -0.5)
    G = (B1 @ sp.diags(g) @ B1.T).tocsr()
    free = ~z["src"]
    gs = g / g.mean()  # conductance scale for the Ohm currents in normalised units
    nx = z["nx_pe"] if pe else z["nx"]
    extra = {}
    if CFG["resid"]:  # Track P2: base drop and absolute injection as inputs; base enters the output
        base = np.load(BASE / Path(path).name)["base"]
        nx = np.column_stack([nx, base * 1e6 / 100, np.log1p(z["inj"] * 1e6)]).astype(np.float32)
        extra = {"base": torch.tensor(base / itot, dtype=torch.float32), "uv": 1e-6 / itot}
    return {
        **extra,
        "nx": torch.tensor(nx), "ex": torch.tensor(z["ex"]), "fx": torch.tensor(z["fx"]),
        "A0": _t(A0), "S_ne": _t(S_ne), "S_en": _t(S_ne.T), "S_ef": _t(S_ef), "S_fe": _t(S_ef.T),
        "B1T": _t(B1.T), "g": torch.tensor(g, dtype=torch.float32), "G": _t(G[free][:, free]),
        "free": torch.tensor(free), "src": torch.tensor(z["src"].astype(np.float32)),
        "y": torch.tensor(z["drop"] / itot, dtype=torch.float32), "yc": torch.tensor(z["cur"] / itot, dtype=torch.float32),
        "i": torch.tensor(z["inj"] / itot, dtype=torch.float32), "gs": float(g.mean()),
    }


def currents(g, d):
    return -g["g"] * spmm(g["B1T"], d[:, None]).squeeze(1)


def spmm(a, x):
    return torch.sparse.mm(a, x)


def loss_fn(g, d):
    ld = ((d - g["y"]) ** 2).mean() / (g["y"] ** 2).mean().clamp_min(1e-30)
    c = currents(g, d)
    lc = ((c - g["yc"]) ** 2).mean() / (g["yc"] ** 2).mean().clamp_min(1e-30)
    r = spmm(g["G"], d[g["free"]][:, None]).squeeze(1) - g["i"][g["free"]]
    lk = (r ** 2).mean() / (g["i"][g["free"]] ** 2).mean().clamp_min(1e-30)
    return ld + lc + 0.1 * lk


def items(role_sets, sp_):
    meta = json.loads((ROOT / "data/pdn_index.json").read_text())["runs"]
    out = {}
    for m in meta:
        if "skip" in m:
            continue
        role, s = sp_[m["run"]]
        if role in role_sets or s in role_sets:
            out.setdefault(s if role == "test" else role, []).append(m["run"])
    return out


class Cache:
    def __init__(self, pe, scramble):
        self.pe, self.scr, self.d = pe, scramble, {}

    def get(self, run, k):
        key = (run, k)
        if key not in self.d:
            s = None if self.scr is None else _seed(self.scr, run, k)
            self.d[key] = graph(CX / f"{run}_k{k}.npz", self.pe, s)
        return self.d[key]


def dims(kind):
    z = np.load(next(CX.glob("*_k0.npz")))
    add = 2 if CFG["resid"] else 0
    return (z["nx_pe"].shape[1] if kind == "node_pe" else z["nx"].shape[1]) + add, z["ex"].shape[1], z["fx"].shape[1]


def train_one(kind, lr, L, seed, epochs, train_runs, val_runs, target=None, log=None):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    m = build(kind, dims(kind), L, target, resid=CFG["resid"])
    cache = Cache(kind == "node_pe", 1 if kind == "cell_scr" else None)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * len(train_runs))
    for ep in range(epochs):
        m.train()
        for run in rng.permutation(train_runs):
            g = cache.get(run, int(rng.integers(0, len(KS))))
            opt.zero_grad()
            loss = loss_fn(g, m(g))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step(), sched.step()
    m.eval()
    with torch.no_grad():
        vl = float(np.mean([loss_fn(cache.get(r, k), m(cache.get(r, k))).item() for r in val_runs for k in (0, 2, 4)]))
    return m, vl, cache


def run_train(epochs, seeds):
    idx = json.loads((ROOT / "data/index.json").read_text())["runs"]
    sp_ = splits(idx)
    sets = items({"train", "val", "test"}, sp_)
    tr, va = sets["train"], sets["val"]
    tests = {s: v for s, v in sets.items() if s not in ("train", "val")}
    tun_p = ROOT / "data" / CFG["tuning"]
    tun = json.loads(tun_p.read_text()) if tun_p.exists() else {}
    tag = ROOT / "data/preds" / CFG["tag"]
    tag.mkdir(parents=True, exist_ok=True)
    res = {"epochs": epochs, "seeds": seeds, "train_runs": len(tr), "val_runs": len(va), "models": {}}

    def target(L):
        return n_params(build("cell", dims("cell"), L, resid=CFG["resid"]))
    for kind in KINDS:
        if kind not in tun:
            best = None
            for lr, L in GRID:
                t = time.time()
                _, vl, _ = train_one(kind, lr, L, 0, epochs, tr, va, target(L))
                print(f"tune {kind} lr {lr} L {L} val {vl:.4f} {time.time() - t:.0f}s", flush=True)
                if best is None or vl < best[0]:
                    best = (vl, lr, L)
            tun[kind] = {"lr": best[1], "layers": best[2], "val": best[0]}
            tun_p.write_text(json.dumps(tun, indent=1))
        lr, L = tun[kind]["lr"], tun[kind]["layers"]
        res["models"][kind] = {"lr": lr, "layers": L, "seeds": []}
        for s in range(seeds):
            t = time.time()
            m, vl, cache = train_one(kind, lr, L, s, epochs, tr, va, target(L))
            preds, times = {}, {}
            with torch.no_grad():
                for set_, runs in tests.items():
                    for r in runs:
                        for k in KS:
                            g = cache.get(r, k)
                            t0 = time.time()
                            preds[f"{r}_k{k}"] = m(g).numpy()
                            times[f"{r}_k{k}"] = time.time() - t0
            np.savez_compressed(tag / f"{kind}_s{s}.npz", **preds)
            res["models"][kind]["seeds"].append({"seed": s, "val": vl, "params": n_params(m), "s": round(time.time() - t),
                                                 "infer_s": times})
            print(f"{kind} s{s} params {n_params(m)} val {vl:.4f} {time.time() - t:.0f}s", flush=True)
            (ROOT / "data" / CFG["results"]).write_text(json.dumps(res, indent=1))
    if not (tag / "truth.npz").exists():
        tru = {}
        for set_, runs in tests.items():
            for r in runs:
                for k in KS:
                    z = np.load(CX / f"{r}_k{k}.npz")
                    itot = float(z["inj"].sum())
                    tru[f"{r}_k{k}"] = z["drop"] / itot
        np.savez_compressed(tag / "truth.npz", **tru)
        (tag / "sets.json").write_text(json.dumps(tests))
    if CFG["resid"]:  # fixed baselines for P2-H1, stored like a one-seed model
        fixed = {"strap_base": {}, "zero": {}}
        for set_, runs in tests.items():
            for r in runs:
                for k in KS:
                    z = np.load(CX / f"{r}_k{k}.npz")
                    fixed["strap_base"][f"{r}_k{k}"] = np.load(BASE / f"{r}_k{k}.npz")["base"] / float(z["inj"].sum())
                    fixed["zero"][f"{r}_k{k}"] = np.zeros(len(z["nodes"]))
        for name, d in fixed.items():
            np.savez_compressed(tag / f"{name}_s0.npz", **d)


# ---------------------------------------------------------------- P-H3: PCG at matched time, and warm start

def pcg(A, b, x0, M, tol=1e-8, maxit=100000, record=None):
    x = x0.copy()
    r = b - A @ x
    z = M(r)
    p = z.copy()
    rz = r @ z
    nb = np.linalg.norm(b)
    t0 = time.perf_counter()
    for it in range(maxit):
        if record is not None:
            record.append((time.perf_counter() - t0, x.copy()))
        if np.linalg.norm(r) <= tol * nb:
            return x, it
        Ap = A @ p
        a = rz / (p @ Ap)
        x += a * p
        r -= a * Ap
        z = M(r)
        rz_new = r @ z
        p = z + (rz_new / rz) * p
        rz = rz_new
    return x, maxit


def run_pcg(design="ws16x16"):
    import scipy.sparse.linalg as spla
    meta = json.loads((ROOT / "data/pdn_index.json").read_text())["runs"]
    run = next(m["run"] for m in meta if m["design"] == design and "skip" not in m)
    z = np.load(CX / f"{run}_k0.npz")
    p = pdn.PDN("", z["nodes"], z["edges"], z["g"], None, None, None, z["inj"], z["src"])
    B = pdn.incidence(p)
    G = (B @ sp.diags(p.g) @ B.T).tocsr()
    f = ~p.src
    A = G[f][:, f].tocsr()
    b = p.inj[f]
    d_true = z["drop"][f]
    t = time.perf_counter()
    spla.spsolve(A.tocsc(), b)
    t_exact = time.perf_counter() - t
    dinv = 1 / A.diagonal()
    t = time.perf_counter()
    ilu = spla.spilu(A.tocsc(), drop_tol=1e-4, fill_factor=10)
    t_ilu = time.perf_counter() - t
    precs = {"jacobi": (lambda r: dinv * r, 0.0), "ilu": (ilu.solve, t_ilu)}
    out = {"design": design, "run": run, "free_nodes": int(f.sum()), "exact_s": t_exact, "ilu_setup_s": t_ilu,
           "maxdrop": float(d_true.max()), "curves": {}, "warm": {}}
    for name, (M, setup) in precs.items():
        rec = []
        _, it = pcg(A, b, np.zeros_like(b), M, record=rec)
        curve = [(tt + setup, float(np.mean(np.abs(x - d_true)) / d_true.max() * 100)) for tt, x in rec[:: max(1, len(rec) // 400)]]
        out["curves"][name] = {"iters_to_1e-8": it, "time_err_pct": curve}
        print(name, "iters", it, "final t", rec[-1][0] + setup, flush=True)
    # warm starts from every saved model prediction on this design
    tag = ROOT / "data/preds/p_main"
    for fpred in sorted(tag.glob("*_s*.npz")):
        d0 = np.load(fpred)[f"{run}_k0"].astype(np.float64) * p.inj.sum()
        for name, (M, _) in precs.items():
            _, it = pcg(A, b, d0[f], M)
            out["warm"].setdefault(name, {})[fpred.stem] = it
    (ROOT / "data/results_p_pcg.json").write_text(json.dumps(out, indent=1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prep", "train", "pcg"])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--only", default="")
    ap.add_argument("--track", choices=list(TRACK), default="p")
    a = ap.parse_args()
    global CFG
    CFG = TRACK[a.track]
    if a.cmd == "prep":
        from chiptdl.dataset import LEF, macro_lefs
        from chiptdl.layout import read_lef
        macros = read_lef(LEF, *macro_lefs())
        idx = {r["run"]: r for r in json.loads((ROOT / "data/index.json").read_text())["runs"]}
        meta = [m for m in json.loads((ROOT / "data/pdn_index.json").read_text())["runs"] if "skip" not in m]
        only = set(filter(None, a.only.split(",")))
        rc, recs = {}, []
        for m in sorted(meta, key=lambda m: m["nodes"]):
            if only and m["design"] not in only:
                continue
            for k in KS:
                rec = prep_one(idx[m["run"]], k, macros, rc)
                recs.append(rec)
                print(json.dumps(rec), flush=True)
        prev = json.loads((ROOT / "data/pdn_cx_index.json").read_text()) if (ROOT / "data/pdn_cx_index.json").exists() else []
        have = {(r["run"], r["k"]) for r in recs}
        (ROOT / "data/pdn_cx_index.json").write_text(json.dumps([r for r in prev if (r["run"], r["k"]) not in have] + recs, indent=1))
    elif a.cmd == "train":
        run_train(a.epochs, a.seeds)
    else:
        run_pcg()


if __name__ == "__main__":
    main()
