"""Per-layer routing (3D): predict each net's routed wire length on met1-met4 and its via count from the placement.

    .venv/bin/python -m chiptdl.train3d [--epochs 150] [--seeds 3] [--models ccnn3d,flat3d,ccnn2d,hgnn,mlp]

Splits are those of chiptdl.train (whole layouts; ws8x8, ws16x16, cim16x4 unseen).
Physics estimate (no learning beyond calibration on the training nets):
    total wire = a * RMST + b * (degree - 1)              (as in chiptdl.train)
    share on layer k = the length-weighted mean share of layer k among training nets in the same RMST decile
    vias = c0 + c1 * (degree - 1) + c2 * RMST            (non-negative least squares)
Metrics per test set:
    layer_err_pct     per net, half the L1 distance between predicted and routed layer shares (0 = right split,
                      100 = all wire on the wrong layers); mean over nets with > 1 um of wire, and length-weighted
    upper_f1          F1 of "the net uses met3/met4 for >= 5 um"
    per-layer MAPE/total error, via MAPE
Writes data/results3d.json and data/models3d.pt.
"""
from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import nnls

from chiptdl import train as T2
from chiptdl.complex3d import LABELS3D, LAYERS
from chiptdl.models import n_params
from chiptdl.models3d import build3d

ROOT = Path(__file__).resolve().parents[1]
K = len(LAYERS)
EPS = np.array([1.0] * K + [1.0])
UPPER_UM = 5.0
HEAD = "share"  # "share": softmax over layers x total length (default); "log": per-layer log residuals


class Physics:
    def fit(self, graphs):
        X = np.concatenate([np.stack([g["rmst"], g["degree"] - 1], 1) for g in graphs])
        wl = np.concatenate([g["y3"][:, :K].sum(1) for g in graphs])
        self.wl = nnls(X, wl)[0]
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

    def to_json(self):
        return {"wl": self.wl.tolist(), "rmst_deciles": self.edges.tolist(), "share": self.share.tolist(),
                "via": self.via.tolist()}


def metrics(pred, y):
    out = {}
    tp, ty = pred[:, :K].sum(1), y[:, :K].sum(1)
    m = ty > 1.0
    sp_ = pred[m, :K] / np.maximum(tp[m, None], 1e-9)
    sy = y[m, :K] / ty[m, None]
    d = 0.5 * np.abs(sp_ - sy).sum(1)
    out["layer_err_pct"] = round(float(100 * d.mean()), 3)
    out["layer_err_lenweighted_pct"] = round(float(100 * (d * ty[m]).sum() / ty[m].sum()), 3)
    up_t = y[:, 2:K].sum(1) >= UPPER_UM
    up_p = pred[:, 2:K].sum(1) >= UPPER_UM
    tp_ = (up_t & up_p).sum()
    out["upper_f1"] = round(float(2 * tp_ / max(up_t.sum() + up_p.sum(), 1)), 4)
    out["upper_nets"] = int(up_t.sum())
    for k, lab in enumerate(LABELS3D):
        e = np.abs(pred[:, k] - y[:, k])
        mm = y[:, k] > EPS[k]
        out[lab] = {"mae": round(float(e.mean()), 4),
                    "mape_pct": round(float(100 * np.mean(e[mm] / y[mm, k])), 3) if mm.any() else None,
                    "total_err_pct": round(float(100 * (pred[:, k].sum() - y[:, k].sum()) / max(y[:, k].sum(), 1e-9)), 3)}
    return out


def tensors(g, norm, norm2d, phys2d, phys):
    t = T2.tensors(g, norm2d, phys2d)
    zv = 3 * np.tanh(((g["vox_x"] - norm["vox"][0]) / norm["vox"][1]) / 3)
    base = phys(g)
    y = g["y3"]
    t.update({"vox_x": torch.tensor(zv, dtype=torch.float32), "V_lat": T2._sp(g["A_lat"], rownorm=True),
              "V_vert": T2._sp(g["A_vert"], rownorm=True),
              "r": torch.tensor((np.log(y + EPS) - np.log(base + EPS) - norm["r"][0]) / norm["r"][1], dtype=torch.float32),
              "base": base, "y": y})
    if HEAD == "share":
        tot_b, tot_y = base[:, :K].sum(1), y[:, :K].sum(1)
        rt = np.log(tot_y + 1.0) - np.log(tot_b + 1.0)
        rv = np.log(y[:, K] + 1.0) - np.log(base[:, K] + 1.0)
        share = y[:, :K] / np.maximum(tot_y[:, None], 1e-9)
        w = tot_y / max(tot_y.mean(), 1e-9)  # length weight: long nets decide upper-layer usage
        t.update({"r2": torch.tensor(np.column_stack([(rt - norm["rt"][0]) / norm["rt"][1], (rv - norm["rv"][0]) / norm["rv"][1]]), dtype=torch.float32),
                  "share": torch.tensor(share, dtype=torch.float32), "w": torch.tensor(w, dtype=torch.float32),
                  "prior": torch.tensor(np.log(base[:, :K] / np.maximum(tot_b[:, None], 1e-9) + 1e-4), dtype=torch.float32)})
    return t


def loss_fn(out, t):
    if HEAD != "share":
        return torch.nn.functional.smooth_l1_loss(out, t["r"])
    logp = torch.log_softmax(t["prior"] + out[:, :K], 1)
    ce = -(t["share"] * logp).sum(1)
    return torch.nn.functional.smooth_l1_loss(out[:, K:], t["r2"]) + (t["w"] * ce).sum() / t["w"].sum()


def predict(model, t, norm):
    with torch.no_grad():
        o = model(t)
        if HEAD == "share":
            sh = torch.softmax(t["prior"] + o[:, :K], 1).numpy()
            o = o.numpy()
            tot = np.exp(np.log(t["base"][:, :K].sum(1) + 1.0) + o[:, K] * norm["rt"][1] + norm["rt"][0]) - 1.0
            via = np.exp(np.log(t["base"][:, K] + 1.0) + o[:, K + 1] * norm["rv"][1] + norm["rv"][0]) - 1.0
            return np.maximum(np.column_stack([tot[:, None] * sh, via]), 0)
        r = o.numpy() * norm["r"][1] + norm["r"][0]
    return np.maximum(np.exp(np.log(t["base"] + EPS) + r) - EPS, 0)


def run(epochs, seeds, models, lr=2e-3, threads=3):
    torch.set_num_threads(threads)
    index = json.loads((ROOT / "data/index.json").read_text())["runs"]
    sp_ = T2.splits(index)
    G = {r["run"]: pickle.load(open(ROOT / "data/complexes" / f"{r['run']}.pkl", "rb")) for r in index}
    tr = [k for k in G if sp_[k][0] == "train"]
    va = [k for k in G if sp_[k][0] == "val"]
    phys2d = T2.fit_physics([G[k] for k in tr])
    phys = Physics().fit([G[k] for k in tr])
    norm2d = {}
    for key, f in (("cell", "cell_x"), ("net", "net_x"), ("tile", "tile_x")):
        X = np.concatenate([G[k][f] for k in tr])
        norm2d[key] = (X.mean(0), X.std(0) + 1e-6)
    R2 = np.concatenate([np.log(G[k]["y"] + T2.EPS) - np.log(T2.physics(G[k], phys2d) + T2.EPS) for k in tr])
    norm2d["r"] = (R2.mean(0), R2.std(0) + 1e-6)
    V = np.concatenate([G[k]["vox_x"] for k in tr])
    R = np.concatenate([np.log(G[k]["y3"] + EPS) - np.log(phys(G[k]) + EPS) for k in tr])
    norm = {"vox": (V.mean(0), V.std(0) + 1e-6), "r": (R.mean(0), R.std(0) + 1e-6)}
    for key, col in (("rt", None), ("rv", K)):
        if col is None:
            a = np.concatenate([np.log(G[k]["y3"][:, :K].sum(1) + 1) - np.log(phys(G[k])[:, :K].sum(1) + 1) for k in tr])
        else:
            a = np.concatenate([np.log(G[k]["y3"][:, K] + 1) - np.log(phys(G[k])[:, K] + 1) for k in tr])
        norm[key] = (float(a.mean()), float(a.std() + 1e-6))
    Tt = {k: tensors(G[k], norm, norm2d, phys2d, phys) for k in G}
    sets = sorted({sp_[k][1] for k in G if sp_[k][0] == "test"})
    keys = {s: [k for k in G if sp_[k][1] == s] for s in sets}
    fc, fn, fv, ft = (Tt[tr[0]][f].shape[1] for f in ("cell_x", "net_x", "vox_x", "tile_x"))
    out = len(LABELS3D) + (1 if HEAD == "share" else 0)
    target = n_params(build3d("ccnn3d", fc, fn, fv, ft, out))
    cat = lambda ks, f: np.concatenate([f(k) for k in ks])  # noqa: E731
    res = {"labels": LABELS3D, "physics": {s: metrics(cat(keys[s], lambda k: Tt[k]["base"]), cat(keys[s], lambda k: Tt[k]["y"]))
                                           for s in sets},
           "physics_model": phys.to_json(),
           "test_sets": {s: {"layouts": len(keys[s]), "nets": int(sum(len(G[k]["y3"]) for k in keys[s]))} for s in sets},
           "models": {}}
    print({s: (res["physics"][s]["layer_err_pct"], res["physics"][s]["upper_f1"]) for s in sets}, flush=True)
    T2.save_preds(f"r2_{HEAD}", "physics", 0, {k: Tt[k]["base"] for k in G if sp_[k][0] == "test"})
    T2.save_preds(f"r2_{HEAD}", "truth", 0, {k: Tt[k]["y"] for k in G if sp_[k][0] == "test"})
    states = {}
    for kind in models:
        runs = []
        for seed in range(seeds):
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed)
            m = build3d(kind, fc, fn, fv, ft, out, None if kind == "ccnn3d" else target)
            opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
            best, best_state, t0 = 1e9, None, time.time()
            for _ in range(epochs):
                m.train()
                for k in rng.permutation(tr):
                    opt.zero_grad()
                    loss = loss_fn(m(Tt[k]), Tt[k])
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                    opt.step()
                sched.step()
                m.eval()
                with torch.no_grad():
                    v = float(np.mean([loss_fn(m(Tt[k]), Tt[k]).item() for k in va]))
                if v < best:
                    best, best_state = v, {kk: vv.clone() for kk, vv in m.state_dict().items()}
            m.load_state_dict(best_state)
            m.eval()
            test = {s: metrics(cat(keys[s], lambda k: predict(m, Tt[k], norm)), cat(keys[s], lambda k: Tt[k]["y"]))
                    for s in sets}
            T2.save_preds(f"r2_{HEAD}", kind, seed, {k: predict(m, Tt[k], norm) for k in G if sp_[k][0] == "test"})
            runs.append({"seed": seed, "val_loss": round(best, 5), "params": n_params(m), "train_s": round(time.time() - t0, 1),
                         "test": test})
            print(kind, seed, n_params(m), round(best, 4), {s: (test[s]["layer_err_pct"], test[s]["upper_f1"]) for s in sets},
                  round(time.time() - t0), "s", flush=True)
            if seed == 0 or best < min(r["val_loss"] for r in runs[:-1]):
                states[kind] = best_state
        q = ("layer_err_pct", "layer_err_lenweighted_pct", "upper_f1")
        res["models"][kind] = {
            "seeds": runs,
            "mean": {s: {**{x: round(float(np.mean([r["test"][s][x] for r in runs])), 3) for x in q},
                         **{lab: {y: round(float(np.mean([r["test"][s][lab][y] or 0 for r in runs])), 3)
                                  for y in ("mape_pct", "total_err_pct", "mae")} for lab in LABELS3D}} for s in sets},
            "std": {s: {x: round(float(np.std([r["test"][s][x] for r in runs])), 3) for x in q} for s in sets}}
        (ROOT / f"data/results3d_{HEAD}.json").write_text(json.dumps(res, indent=1))
    torch.save({"states": states}, ROOT / f"data/models3d_{HEAD}.pt")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--models", default="ccnn3d,flat3d,ccnn2d,hgnn,mlp")
    ap.add_argument("--head", default="share", choices=["share", "log"])
    a = ap.parse_args()
    global HEAD
    HEAD = a.head
    run(a.epochs, a.seeds, a.models.split(","))


if __name__ == "__main__":
    main()
