"""Round 3, Track A (pre-registered 2026-11-27): controls, matched-information baselines, scrambles, residual test.

    .venv/bin/python -m chiptdl.r3 controls [--epochs 100] [--seeds 5]
    .venv/bin/python -m chiptdl.r3 real --task r1|r2 --cond shown|hidden [--epochs 150] [--seeds 5]

Conditions
  shown   every feature
  hidden  aggregates lifted from nets removed on every rank: nets (rudy_mean, rudy_max, util_mean, pins_in_box),
          cells (tile_util, tile_pins), tiles (rudy, rudy_h, rudy_v, log_nets), voxels (dir_demand_over_cap, rudy,
          log_nets). Native placement facts stay (cell utilisation, pin density, coordinates, track supply, blockage).
Models (all matched to the TDL's parameter count at the same depth, same epochs and selection)
  mlp, hgnn, gcn (clique expansion), hgnn_pool (hypergraph + per-net pooled tile/voxel features: the same information
  the TDL's higher rank holds, without messages), hgnn_rwse (hypergraph + random-walk return probabilities on the
  Hasse graph of cells, nets and tiles), tdl, tdl_scr (TDL on a degree-preserving scramble of the net-tile incidence),
  gbdt (gradient-boosted trees on net + pooled features); and for r2 tdl3d / tdl3d_scr (voxels, vertical messages).
Tuning: on the `shown` condition, seed 0, every model gets the same grid (lr 1e-3/2e-3/4e-3 x depth 2/3), chosen on
validation loss; the chosen config is reused for `hidden` and for seeds 0-4.
Per-net test predictions go to data/preds/<tag>/ for chiptdl.stats.
"""
from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
from scipy.optimize import nnls
from scipy.sparse.csgraph import shortest_path

from chiptdl import protocol
from chiptdl.complex import CELL_F, NET_F, TILE_F
from chiptdl.complex3d import LAYERS, VOX_F
from chiptdl.models_v2 import build, n_params

ROOT = Path(__file__).resolve().parents[1]
K = len(LAYERS)
EPS1 = np.array([1.0, 0.1, 0.05, 1.0])
HIDE = {"net": ("rudy_mean", "rudy_max", "util_mean", "pins_in_box"), "cell": ("tile_util", "tile_pins"),
        "tile": ("rudy", "rudy_h", "rudy_v", "log_nets"), "vox": ("dir_demand_over_cap", "rudy", "log_nets")}
NAMES = {"net": NET_F, "cell": CELL_F, "tile": TILE_F, "vox": VOX_F}
GRID = [(lr, L) for lr in (1e-3, 2e-3, 4e-3) for L in (2, 3)]


# ------------------------------------------------------------------ operators and features
def sym(B):
    """D_a^-1/2 B D_b^-1/2 for a non-negative (a x b) incidence."""
    B = sp.csr_matrix(B, dtype=np.float64)
    da, db = np.asarray(B.sum(1)).ravel(), np.asarray(B.sum(0)).ravel()
    return sp.diags(1 / np.sqrt(np.maximum(da, 1e-12))) @ B @ sp.diags(1 / np.sqrt(np.maximum(db, 1e-12)))


def rownorm(A):
    A = sp.csr_matrix(A, dtype=np.float64)
    return sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1e-12)) @ A


def T(a):
    return torch.tensor(np.asarray(a), dtype=torch.float32)


def tsp(m):
    c = sp.coo_matrix(m)
    return torch.sparse_coo_tensor(np.vstack([c.row, c.col]), c.data.astype(np.float32), c.shape).coalesce()


def clique(B01, max_deg=64):
    deg = np.asarray(B01.sum(0)).ravel()
    w = np.where((deg >= 2) & (deg <= max_deg), 1 / np.maximum(deg - 1, 1), 0)
    A = (B01 @ sp.diags(w) @ B01.T).tocsr()
    A.setdiag(0)
    A.eliminate_zeros()
    return sym(A + sp.eye(A.shape[0]))


def rwse(g, steps=(2, 4, 6, 8, 10, 12, 14, 16), probes=16, seed=0):
    """Random-walk return probabilities diag(P^k) at the net nodes of the Hasse graph (cells, nets, tiles; cell-net,
    net-tile and tile-tile incidences), estimated with Rademacher probes (Hutchinson)."""
    B01, B12, A2 = g["B01"].tocsr(), (g["B12"] > 0).astype(float).tocsr(), g["A2"].tocsr()
    C, N = B01.shape
    Tn = A2.shape[0]
    A = sp.bmat([[None, B01, None], [B01.T, None, B12], [None, B12.T, A2]], format="csr")
    P = rownorm(A)
    rng = np.random.default_rng(seed)
    Z = rng.choice([-1.0, 1.0], size=(A.shape[0], probes))
    out, X, k = [], Z.copy(), 0
    for s in range(1, max(steps) + 1):
        X = P @ X
        if s in steps:
            out.append((Z[C:C + N] * X[C:C + N]).mean(1))
    return np.stack(out, 1).astype(np.float32)


def pooled(g, z_tile, z_vox=None):
    """Per net: weighted mean and std of its tiles' features (and per-layer voxel means) over its bounding box."""
    W = rownorm(g["B12"])
    m = W @ z_tile
    sd = np.sqrt(np.maximum(W @ (z_tile ** 2) - m ** 2, 0))
    parts = [m, sd]
    if z_vox is not None:
        Tn = z_tile.shape[0]
        parts += [W @ z_vox[k * Tn:(k + 1) * Tn] for k in range(K)]
    return np.concatenate(parts, 1).astype(np.float32)


def scramble(B12, seed):
    """Degree-preserving rewiring of the net-tile incidence: the tile end of every (net, tile, weight) entry is
    shuffled across entries, so every net keeps its number of tiles and every tile its number of nets, but which nets
    share a tile (and which tiles a net sees) is random. (Relabelling tiles would be an isomorphism and keep the
    co-membership; round 3's first smoke test showed that, see the Track A note.)"""
    c = sp.coo_matrix(B12)
    perm = np.random.default_rng(seed).permutation(len(c.col))
    out = sp.csr_matrix((c.data, (c.row, c.col[perm])), shape=B12.shape)
    out.sum_duplicates()
    return out


# ------------------------------------------------------------------ physics bases
def fit_r1(graphs):
    X = np.concatenate([np.stack([g["rmst"], g["degree"] - 1], 1) for g in graphs])
    Y = np.concatenate([g["y"] for g in graphs])
    return np.stack([nnls(X, Y[:, k])[0] for k in range(4)])


def base_r1(g, coef):
    return np.stack([g["rmst"], g["degree"] - 1], 1) @ coef.T


class Phys2:
    def fit(self, graphs):
        X = np.concatenate([np.stack([g["rmst"], g["degree"] - 1], 1) for g in graphs])
        self.wl = nnls(X, np.concatenate([g["y3"][:, :K].sum(1) for g in graphs]))[0]
        rm = np.concatenate([g["rmst"] for g in graphs])
        self.edges = np.quantile(rm, np.linspace(0, 1, 11)[1:-1])
        b = np.digitize(rm, self.edges)
        Y = np.concatenate([g["y3"][:, :K] for g in graphs])
        self.share = np.stack([Y[b == i].sum(0) / max(Y[b == i].sum(), 1e-9) for i in range(10)])
        Xv = np.column_stack([np.ones(len(X)), X[:, 1], X[:, 0]])
        self.via = nnls(Xv, np.concatenate([g["y3"][:, K] for g in graphs]))[0]
        return self

    def __call__(self, g):
        tot = np.stack([g["rmst"], g["degree"] - 1], 1) @ self.wl
        sh = self.share[np.digitize(g["rmst"], self.edges)]
        via = np.column_stack([np.ones(len(tot)), g["degree"] - 1, g["rmst"]]) @ self.via
        return np.column_stack([tot[:, None] * sh, via])


# ------------------------------------------------------------------ synthetic controls (pre-registration A4)
def control_targets(g, hole_frac=0.3, seed=0):
    """(c1) tile competition: log1p of the share-weighted number of nets over a net's tiles (needs the tile level;
    the per-tile net count is hidden in the `hidden` condition);
    (c2) hole shadow: a hole of 30% x 30% of the die at a random column per layout, its rows covering the middle row
    (b1 = 1; a design with a real macro uses the macro instead); per net, the
    extra lattice distance, beyond Manhattan, from the middle of the die's right edge to the net's centre tile, in
    units of (nx + ny) / 10. Non-zero only in the hole's shadow, which depends on where the hole is, often far outside
    the net's own tiles: it needs the hole (a cycle) and long-range propagation;
    (c3) own pins only: log1p(HPWL) * sqrt(degree) / 3 (no structure needed)."""
    B12 = g["B12"].tocsr()
    n_t = np.asarray((B12 > 0).sum(0)).ravel()
    c1 = np.log1p(rownorm(B12) @ n_t)
    c3 = np.log1p(g["hpwl"]) * np.sqrt(g["degree"]) / 3
    nx, ny = g["grid"]
    Tn = nx * ny
    rng = np.random.default_rng(seed + int(np.sum(g["hpwl"]) * 1000) % (2 ** 31))  # per layout
    hx, hy = max(int(round(nx * hole_frac)), 2), max(int(round(ny * hole_frac)), 2)
    ia = int(rng.integers(1, max(nx - hx - 1, 2)))  # random column; rows always cover the reference row
    ja = int(rng.integers(max(ny // 2 - hy + 1, 1), min(ny // 2, ny - hy - 1) + 1))
    ii, jj = np.divmod(np.arange(Tn), ny)
    hole = ((ii >= ia) & (ii < ia + hx) & (jj >= ja) & (jj < ja + hy)).astype(float)
    macro = g["tile_x"][:, TILE_F.index("macro_frac")] > 0.5
    if macro.any():  # a design with a real macro uses it as the hole
        hole = macro.astype(float)
    keep = hole == 0
    Dk = sp.diags(keep.astype(float))
    A = (Dk @ g["A2"].tocsr() @ Dk).tocsr()
    A.eliminate_zeros()
    ref = (nx - 1) * ny + ny // 2
    d = shortest_path(A, unweighted=True, indices=[ref])[0]
    man = np.abs(ii - (nx - 1)) + np.abs(jj - ny // 2)
    extra = np.where(np.isfinite(d), d - man, 0.0)
    W = rownorm(B12)
    centre = np.asarray(W @ np.column_stack([ii, jj])).round().astype(int)  # RUDY-weighted centre tile of each net
    ct = np.clip(centre[:, 0], 0, nx - 1) * ny + np.clip(centre[:, 1], 0, ny - 1)
    c2 = extra[ct] * 10 / (nx + ny)
    return {"c1": c1, "c2": c2, "c3": c3, "hole": hole}


# ------------------------------------------------------------------ data
def load_all():
    index = json.loads((ROOT / "data/index.json").read_text())["runs"]
    G = {r["run"]: pickle.load(open(ROOT / "data/complexes" / f"{r['run']}.pkl", "rb")) for r in index}
    spl = protocol.splits(index, G)
    protocol.check(index, spl)
    return index, G, spl


def norms(G, keys, cond, voxels):
    out = {}
    for rank, f in (("net", "net_x"), ("cell", "cell_x"), ("tile", "tile_x")) + ((("vox", "vox_x"),) if voxels else ()):
        X = np.concatenate([G[k][f] for k in keys])
        out[rank] = (X.mean(0), X.std(0) + 1e-6)
    return out


def zf(x, nm, rank, cond):
    z = 3 * np.tanh(((x - nm[rank][0]) / nm[rank][1]) / 3)
    if cond == "hidden":
        z = z.copy()
        z[:, [NAMES[rank].index(f) for f in HIDE[rank]]] = 0.0
    return z.astype(np.float32)


def prep(g, nm, cond, voxels=False, scr_seed=None, extra=None, hole=None):
    B12 = scramble(g["B12"], scr_seed) if scr_seed is not None else g["B12"]
    tile = zf(g["tile_x"], nm, "tile", cond)
    if hole is not None:
        tile = tile.copy()
        tile[:, TILE_F.index("macro_frac")] = hole * 3.0  # the synthetic hole is a native blockage feature
    S_nc = sym(g["B01"].T)
    S_nt = sym(B12)
    t = {"cell_x": T(zf(g["cell_x"], nm, "cell", cond)), "tile_x": T(tile),
         "S_nc": tsp(S_nc), "S_cn": tsp(S_nc.T), "S_nt": tsp(S_nt), "S_tn": tsp(S_nt.T),
         "T2T": tsp(rownorm(g["A2"]))}
    net = zf(g["net_x"], nm, "net", cond)
    vox = None
    if voxels:
        vox = zf(g["vox_x"], nm, "vox", cond)
        t.update({"vox_x": T(vox), "V_lat": tsp(rownorm(g["A_lat"])), "V_vert": tsp(rownorm(g["A_vert"]))})
    if extra == "pool":
        net = np.concatenate([net, pooled(g, tile, vox)], 1)
    elif extra == "rwse":
        net = np.concatenate([net, np.clip(np.log(np.maximum(g["_rwse"], 1e-6)), -8, 0) / 4], 1)
    elif extra == "clique":
        t["S_cc"] = tsp(clique(g["B01"].tocsr()))
    t["net_x"] = T(net)
    return t


SPEC = {  # model -> (TNet kind, input extra, scramble, voxels)
    "mlp": ("mlp", None, False, False), "hgnn": ("hgnn", None, False, False), "gcn": ("gcn", "clique", False, False),
    "hgnn_pool": ("hgnn", "pool", False, False), "hgnn_rwse": ("hgnn", "rwse", False, False),
    "tdl": ("tdl", None, False, False), "tdl_scr": ("tdl", None, True, False),
    "tdl3d": ("tdl", None, False, True), "tdl3d_scr": ("tdl", None, True, True),
    "hgnn_pool3d": ("hgnn", "pool", False, True),
}


# ------------------------------------------------------------------ training
def save_preds(tag, kind, seed, preds):
    d = ROOT / "data/preds" / tag
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / f"{kind}_s{seed}.npz", **preds)


def train_one(model, Tt, tr, va, loss_fn, epochs, lr, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    best, best_state, gnorm = 1e9, None, {}
    for ep in range(epochs):
        model.train()
        for k in rng.permutation(tr):
            opt.zero_grad()
            loss = loss_fn(model(Tt[k]), Tt[k])
            loss.backward()
            if ep == epochs - 1:
                for name, mod in (("nets", getattr(model, "en", None)), ("cells", getattr(model, "ec", None)),
                                  ("higher", getattr(model, "eh", None))):
                    if mod is not None:
                        gnorm.setdefault(name, []).append(float(sum(p.grad.norm() ** 2 for p in mod.parameters()) ** 0.5))
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            v = float(np.mean([loss_fn(model(Tt[k]), Tt[k]).item() for k in va]))
        if v < best:
            best, best_state = v, {a: b.clone() for a, b in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    return best, {k: round(float(np.mean(v)), 5) for k, v in gnorm.items()}


def gbdt_fit_predict(Xtr, Ytr, Xte_list, seed):
    from sklearn.ensemble import HistGradientBoostingRegressor
    models = [HistGradientBoostingRegressor(max_iter=300, learning_rate=0.08, max_leaf_nodes=63, random_state=seed)
              .fit(Xtr, Ytr[:, j]) for j in range(Ytr.shape[1])]
    return [np.stack([m.predict(X) for m in models], 1) for X in Xte_list]


def run_task(task, cond, epochs, seeds, models, tag=None):
    """task: r1 | r2 | c1 | c2 | c3."""
    torch.set_num_threads(3)
    index, G, spl = load_all()
    use = [k for k in G if spl[k][0] != "dup"]
    tr = [k for k in use if spl[k][0] == "train"]
    va = [k for k in use if spl[k][0] == "val"]
    te = [k for k in use if spl[k][0] == "test"]
    voxels = task == "r2"
    nm = norms(G, tr, cond, voxels)
    tag = tag or f"r3_{task}_{cond}"
    ctrl = task.startswith("c")
    # targets
    Y, base, holes = {}, {}, {}
    if task == "r1":
        coef = fit_r1([G[k] for k in tr])
        for k in use:
            base[k] = base_r1(G[k], coef)
            Y[k] = G[k]["y"]
        R = np.concatenate([np.log(Y[k] + EPS1) - np.log(base[k] + EPS1) for k in tr])
        rn = (R.mean(0), R.std(0) + 1e-6)
        out_dim = 4
    elif task == "r2":
        ph = Phys2().fit([G[k] for k in tr])
        for k in use:
            base[k] = ph(G[k])
            Y[k] = G[k]["y3"]
        rt = np.concatenate([np.log(Y[k][:, :K].sum(1) + 1) - np.log(base[k][:, :K].sum(1) + 1) for k in tr])
        rv = np.concatenate([np.log(Y[k][:, K] + 1) - np.log(base[k][:, K] + 1) for k in tr])
        rn = ((rt.mean(), rv.mean()), (rt.std() + 1e-6, rv.std() + 1e-6))
        out_dim = K + 2
    else:
        for k in use:
            ct = control_targets(G[k])
            Y[k] = ct[task][:, None]
            holes[k] = ct["hole"] if task == "c2" else None
        Yt = np.concatenate([Y[k] for k in tr])
        rn = (Yt.mean(0), Yt.std(0) + 1e-6)
        out_dim = 1
    if "hgnn_rwse" in models:
        for k in use:
            if "_rwse" not in G[k]:
                G[k]["_rwse"] = rwse(G[k])

    def tensors(k, spec_key, scr_seed=None):
        kind, extra, scr, vox = SPEC[spec_key]
        t = prep(G[k], nm, cond, voxels=vox and voxels, scr_seed=(scr_seed if scr else None), extra=extra,
                 hole=holes.get(k) if ctrl and task == "c2" else None)
        y = Y[k]
        if task == "r1":
            t["r"] = T((np.log(y + EPS1) - np.log(base[k] + EPS1) - rn[0]) / rn[1])
        elif task == "r2":
            tot_b, tot_y = base[k][:, :K].sum(1), y[:, :K].sum(1)
            t["r2"] = T(np.column_stack([(np.log(tot_y + 1) - np.log(tot_b + 1) - rn[0][0]) / rn[1][0],
                                         (np.log(y[:, K] + 1) - np.log(base[k][:, K] + 1) - rn[0][1]) / rn[1][1]]))
            t["share"] = T(y[:, :K] / np.maximum(tot_y[:, None], 1e-9))
            t["w"] = T(tot_y / max(tot_y.mean(), 1e-9))
            t["prior"] = T(np.log(base[k][:, :K] / np.maximum(tot_b[:, None], 1e-9) + 1e-4))
        else:
            t["r"] = T((y - rn[0]) / rn[1])
        return t

    def loss_fn(o, t):
        if task == "r2":
            logp = torch.log_softmax(t["prior"] + o[:, :K], 1)
            ce = -(t["share"] * logp).sum(1)
            return torch.nn.functional.smooth_l1_loss(o[:, K:], t["r2"]) + (t["w"] * ce).sum() / t["w"].sum()
        return torch.nn.functional.smooth_l1_loss(o, t["r"])

    def to_pred(o, k):
        o = o.detach().numpy()
        if task == "r1":
            return np.exp(np.log(base[k] + EPS1) + o * rn[1] + rn[0]) - EPS1
        if task == "r2":
            pr = np.log(base[k][:, :K] / np.maximum(base[k][:, :K].sum(1, keepdims=True), 1e-9) + 1e-4)
            sh = np.exp(pr + o[:, :K])
            sh /= sh.sum(1, keepdims=True)
            tot = np.exp(np.log(base[k][:, :K].sum(1) + 1) + o[:, K] * rn[1][0] + rn[0][0]) - 1
            via = np.exp(np.log(base[k][:, K] + 1) + o[:, K + 1] * rn[1][1] + rn[0][1]) - 1
            return np.maximum(np.column_stack([tot[:, None] * sh, via]), 0)
        return o * rn[1] + rn[0]

    save_preds(tag, "truth", 0, {k: Y[k] for k in te})
    if not ctrl:
        save_preds(tag, "physics", 0, {k: base[k] for k in te})
    cfg_path = ROOT / "data/r3_tuning.json"
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    res_path = ROOT / f"data/results_{tag}.json"
    res = json.loads(res_path.read_text()) if res_path.exists() else {"task": task, "cond": cond, "models": {}}
    dims_of = lambda t: (t["cell_x"].shape[1], t["net_x"].shape[1], (t["vox_x"] if "vox_x" in t else t["tile_x"]).shape[1])  # noqa: E731
    for mname in models:
        t0 = time.time()
        if mname == "gbdt":
            ex = lambda k: prep(G[k], nm, cond, voxels=voxels, extra="pool")["net_x"].numpy()  # noqa: E731
            tgt = lambda k: (tensors(k, "hgnn")["r2"].numpy() if task == "r2" else tensors(k, "hgnn")["r"].numpy())  # noqa: E731
            Xtr = np.concatenate([ex(k) for k in tr])
            if task == "r2":  # trees on shares: one regressor per layer share plus total and vias
                ytr = np.concatenate([np.column_stack([tensors(k, "hgnn")["share"].numpy(), tgt(k)]) for k in tr])
            else:
                ytr = np.concatenate([tgt(k) for k in tr])
            for seed in range(seeds):
                P = gbdt_fit_predict(Xtr, ytr, [ex(k) for k in te], seed)
                preds = {}
                for k, p in zip(te, P):
                    if task == "r2":
                        sh = np.clip(p[:, :K], 1e-4, None)
                        o = np.column_stack([np.log(sh) - np.log(base[k][:, :K] / np.maximum(base[k][:, :K].sum(1, keepdims=True), 1e-9) + 1e-4), p[:, K:]])
                        preds[k] = to_pred(torch.tensor(o), k)
                    else:
                        preds[k] = to_pred(torch.tensor(p), k)
                save_preds(tag, mname, seed, preds)
            res["models"][mname] = {"params": None, "train_s": round(time.time() - t0, 1), "config": "fixed"}
            print(mname, "done", round(time.time() - t0), "s", flush=True)
            res_path.write_text(json.dumps(res, indent=1))
            continue
        key = f"{task}/{mname}"
        Tt = {k: tensors(k, mname, scr_seed=1000 + i) for i, k in enumerate(use)}
        dims = dims_of(Tt[tr[0]])
        kind, _, _, vox = SPEC[mname]
        vox = vox and voxels
        ref_dims = (len(CELL_F), len(NET_F), len(VOX_F) if voxels else len(TILE_F))
        if key not in cfg:  # tuning on the shown condition, seed 0
            best = None
            for lr, L in GRID:
                target = n_params(build("tdl", ref_dims, out_dim, layers=L, voxels=voxels))
                m = build(kind, dims, out_dim, None if (mname == "tdl3d" or (mname == "tdl" and not voxels)) else target,
                          layers=L, voxels=vox)
                v, _ = train_one(m, Tt, tr, va, loss_fn, max(epochs // 3, 20), lr, 0)
                if best is None or v < best[0]:
                    best = (v, lr, L)
            cfg[key] = {"lr": best[1], "layers": best[2], "val": round(best[0], 5)}
            cfg_path.write_text(json.dumps(cfg, indent=1))
        lr, L = cfg[key]["lr"], cfg[key]["layers"]
        target = n_params(build("tdl", ref_dims, out_dim, layers=L, voxels=voxels))
        runs = []
        for seed in range(seeds):
            m = build(kind, dims, out_dim, None if (mname == "tdl3d" or (mname == "tdl" and not voxels)) else target,
                      layers=L, voxels=vox)
            v, gn = train_one(m, Tt, tr, va, loss_fn, epochs, lr, seed)
            with torch.no_grad():
                preds = {k: to_pred(m(Tt[k], log=(k == te[0])), k) for k in te}
            shares = m.last_shares
            save_preds(tag, mname, seed, preds)
            runs.append({"seed": seed, "val": round(v, 5), "grad_norm": gn,
                         "msg_norm_last_layer": [round(x, 4) for x in shares[-1]] if shares else None})
            print(mname, seed, n_params(m), round(v, 4), gn, round(time.time() - t0), "s", flush=True)
        res["models"][mname] = {"params": n_params(m), "config": cfg[key], "train_s": round(time.time() - t0, 1),
                                "seeds": runs}
        res_path.write_text(json.dumps(res, indent=1))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["controls", "real", "depth"])
    ap.add_argument("--task", default="r1")
    ap.add_argument("--cond", default="shown")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--models", default="")
    a = ap.parse_args()
    if a.what == "controls":
        for task in ("c3", "c1", "c2"):
            run_task(task, "hidden", a.epochs, a.seeds, (a.models or "mlp,hgnn,hgnn_pool,tdl,tdl_scr").split(","))
    elif a.what == "depth":
        for task in ("c1", "c2"):
            for L in (1, 2, 4, 6, 8):
                cfgp = ROOT / "data/r3_tuning.json"
                cfg = json.loads(cfgp.read_text())
                cfg[f"{task}/tdl"] = {"lr": cfg.get(f"{task}/tdl", {}).get("lr", 2e-3), "layers": L, "val": None}
                cfgp.write_text(json.dumps(cfg, indent=1))
                run_task(task, "hidden", a.epochs, 3, ["tdl"], tag=f"r3_{task}_depth{L}")
    else:
        default = ("mlp,hgnn,gcn,hgnn_pool,hgnn_rwse,tdl,tdl_scr,gbdt" if a.task == "r1"
                   else "mlp,hgnn,hgnn_pool3d,tdl,tdl3d,tdl3d_scr,gbdt")
        run_task(a.task, a.cond, a.epochs, a.seeds, (a.models or default).split(","))


if __name__ == "__main__":
    main()
