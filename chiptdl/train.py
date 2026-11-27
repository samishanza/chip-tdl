"""Train and compare: physics estimate vs MLP vs hypergraph vs tile-only vs the combinatorial-complex network.

    .venv/bin/python -m chiptdl.train [--epochs 80] [--seeds 3] [--models ccnn,hgnn,tilenet,mlp]

Splits (whole layouts):
  train   mac8 runs (70% of distinct settings), array4x4, ws4x4
  val     mac8 runs (10%)
  test    mac8/in_family (20% of mac8 settings), and unseen designs ws8x8, ws16x16 (larger arrays of the same
          generator as ws4x4) and cim16x4 (compute-in-memory macro design)
Physics estimate per label: y = a * RMST + b * (degree - 1), non-negative least squares on the training nets
(a calibrated wire-load model: OpenROAD's estimate_parasitics uses a Steiner tree times per-um layer RC).
Writes data/results.json and data/models.pt.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import time
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import nnls

from chiptdl.complex import CELL_F, LABELS, NET_F
from chiptdl.models import VARIANTS, build, n_params

ROOT = Path(__file__).resolve().parents[1]
TAG = ""
EPS = np.array([1.0, 0.1, 0.05, 1.0])  # um, fF, fF, ohm: floors for the log and for MAPE
UNSEEN = ("ws8x8", "ws16x16", "cim16x4")


def splits(index):
    out = {}
    mac = sorted({json.dumps(r["settings"], sort_keys=True) for r in index if r["design"] == "mac8"},
                 key=lambda s: hashlib.sha1(s.encode()).hexdigest())
    n = len(mac)
    role = {s: ("train" if k < 0.7 * n else "val" if k < 0.8 * n else "test") for k, s in enumerate(mac)}
    for r in index:
        if r["design"] == "mac8":
            sp_ = role[json.dumps(r["settings"], sort_keys=True)]
            out[r["run"]] = (sp_, "mac8/in_family" if sp_ == "test" else sp_)
        elif r["design"] in UNSEEN:
            out[r["run"]] = ("test", f"{r['design']}/unseen_design")
        else:
            out[r["run"]] = ("train", "train")
    return out


def _sp(m, rownorm=False, colnorm=False, transpose=False):
    m = m.T.tocsr() if transpose else m.tocsr()
    m = m.astype(np.float64)
    if rownorm:
        s = np.asarray(m.sum(1)).ravel()
        m = m.multiply(1 / np.maximum(s, 1e-12)[:, None]).tocsr()
    c = m.tocoo()
    return torch.sparse_coo_tensor(np.vstack([c.row, c.col]), c.data.astype(np.float32), c.shape).coalesce()


NET_LOC = [NET_F.index(f) for f in ("rudy_mean", "rudy_max", "util_mean", "pins_in_box")]
CELL_LOC = [CELL_F.index(f) for f in ("tile_util", "tile_pins")]
DROP_LOC = False  # diagnostic: hide the tile-derived density features from nets and cells, so only the tile rank has them


def tensors(g, norm, phys):
    T = lambda a: torch.tensor(a, dtype=torch.float32)  # noqa: E731

    def z(x, k):
        out = 3 * np.tanh(((x - norm[k][0]) / norm[k][1]) / 3)
        if DROP_LOC and k in ("net", "cell"):
            out = out.copy()
            out[:, NET_LOC if k == "net" else CELL_LOC] = 0.0
        return out
    base = physics(g, phys)
    y = g["y"]
    return {"cell_x": T(z(g["cell_x"], "cell")), "net_x": T(z(g["net_x"], "net")), "tile_x": T(z(g["tile_x"], "tile")),
            "C2N": _sp(g["B01"], rownorm=True, transpose=True), "N2C": _sp(g["B01"], rownorm=True),
            "T2N": _sp(g["B12"], rownorm=True), "N2T": _sp(g["B12"], transpose=True),
            "T2T": _sp(g["A2"], rownorm=True),
            "r": T((np.log(y + EPS) - np.log(base + EPS) - norm["r"][0]) / norm["r"][1]),
            "base": base, "y": y}


def physics(g, coef):
    X = np.stack([g["rmst"], g["degree"] - 1], 1)
    return X @ coef.T  # (N, 4)


def fit_physics(graphs):
    X = np.concatenate([np.stack([g["rmst"], g["degree"] - 1], 1) for g in graphs])
    Y = np.concatenate([g["y"] for g in graphs])
    return np.stack([nnls(X, Y[:, k])[0] for k in range(Y.shape[1])])


def metrics(pred, y):
    out = {}
    for k, lab in enumerate(LABELS):
        m = y[:, k] > EPS[k]
        e = np.abs(pred[m, k] - y[m, k])
        out[lab] = {"mape_pct": round(float(100 * np.mean(e / y[m, k])), 3), "mae": round(float(e.mean()), 4),
                    "total_err_pct": round(float(100 * (pred[:, k].sum() - y[:, k].sum()) / y[:, k].sum()), 3),
                    "nets": int(m.sum())}
    return out


def save_preds(tag, kind, seed, preds: dict):
    """Per-net predictions on every test layout (data/preds/<tag>/<kind>_s<seed>.npz), for bootstrap intervals."""
    d = ROOT / "data/preds" / tag
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / f"{kind}_s{seed}.npz", **preds)


def predict(model, t, norm):
    with torch.no_grad():
        r = model(t).numpy() * norm["r"][1] + norm["r"][0]
    return np.exp(np.log(t["base"] + EPS) + r) - EPS


def run(epochs, seeds, models, lr=2e-3, threads=3):
    torch.set_num_threads(threads)
    index = json.loads((ROOT / "data/index.json").read_text())["runs"]
    sp_ = splits(index)
    G = {r["run"]: pickle.load(open(ROOT / "data/complexes" / f"{r['run']}.pkl", "rb")) for r in index}
    design = {r["run"]: r["design"] for r in index}
    tr = [k for k in G if sp_[k][0] == "train"]
    phys = fit_physics([G[k] for k in tr])
    norm = {}
    for key, f in (("cell", "cell_x"), ("net", "net_x"), ("tile", "tile_x")):
        X = np.concatenate([G[k][f] for k in tr])
        norm[key] = (X.mean(0), X.std(0) + 1e-6)
    R = np.concatenate([np.log(G[k]["y"] + EPS) - np.log(physics(G[k], phys) + EPS) for k in tr])
    norm["r"] = (R.mean(0), R.std(0) + 1e-6)
    Tt = {k: tensors(G[k], norm, phys) for k in G}
    sets = sorted({sp_[k][1] for k in G if sp_[k][0] == "test"})
    fc, fn, ft = (Tt[tr[0]][f].shape[1] for f in ("cell_x", "net_x", "tile_x"))
    target = n_params(build("ccnn", fc, fn, ft))

    def evaluate(model, keys):
        P = np.concatenate([predict(model, Tt[k], norm) for k in keys])
        return metrics(P, np.concatenate([Tt[k]["y"] for k in keys]))

    res = {"labels": LABELS, "physics_coef": phys.tolist(),
           "splits": {k: {"split": v[0], "set": v[1], "design": design[k]} for k, v in sp_.items()},
           "test_sets": {s: {"layouts": sum(sp_[k][1] == s for k in G),
                             "nets": int(sum(len(G[k]["y"]) for k in G if sp_[k][1] == s))} for s in sets},
           "physics": {s: metrics(np.concatenate([Tt[k]["base"] for k in G if sp_[k][1] == s]),
                                  np.concatenate([Tt[k]["y"] for k in G if sp_[k][1] == s])) for s in sets},
           "models": {}}
    print(json.dumps(res["physics"], indent=0)[:1500], flush=True)
    save_preds(f"r1{TAG}", "physics", 0, {k: Tt[k]["base"] for k in G if sp_[k][0] == "test"})
    save_preds(f"r1{TAG}", "truth", 0, {k: Tt[k]["y"] for k in G if sp_[k][0] == "test"})
    states = {}
    va = [k for k in G if sp_[k][0] == "val"]
    for kind in models:
        runs = []
        for seed in range(seeds):
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed)
            m = build(kind, fc, fn, ft, None if kind == "ccnn" else target)
            opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
            best, best_state, t0 = 1e9, None, time.time()
            for ep in range(epochs):
                m.train()
                for k in rng.permutation(tr):
                    opt.zero_grad()
                    loss = torch.nn.functional.smooth_l1_loss(m(Tt[k]), Tt[k]["r"])
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                    opt.step()
                sched.step()
                m.eval()
                with torch.no_grad():
                    v = float(np.mean([torch.nn.functional.smooth_l1_loss(m(Tt[k]), Tt[k]["r"]).item() for k in va]))
                if v < best:
                    best, best_state = v, {kk: vv.clone() for kk, vv in m.state_dict().items()}
            m.load_state_dict(best_state)
            m.eval()
            test = {s: evaluate(m, [k for k in G if sp_[k][1] == s]) for s in sets}
            save_preds(f"r1{TAG}", kind, seed, {k: predict(m, Tt[k], norm) for k in G if sp_[k][0] == "test"})
            runs.append({"seed": seed, "val_loss": round(best, 5), "params": n_params(m), "hidden": m.en[0].out_features,
                         "train_s": round(time.time() - t0, 1), "test": test})
            print(kind, seed, n_params(m), round(best, 4),
                  {s: test[s]["c_total_ff"]["mape_pct"] for s in sets}, round(time.time() - t0), "s", flush=True)
            if seed == 0 or best < min(r["val_loss"] for r in runs[:-1]):
                states[kind] = best_state
        mean = {s: {lab: {q: round(float(np.mean([r["test"][s][lab][q] for r in runs])), 3) for q in ("mape_pct", "total_err_pct")}
                    for lab in LABELS} for s in sets}
        std = {s: {lab: round(float(np.std([r["test"][s][lab]["mape_pct"] for r in runs])), 3) for lab in LABELS} for s in sets}
        res["models"][kind] = {"seeds": runs, "mean": mean, "std_mape": std}
        (ROOT / f"data/results{TAG}.json").write_text(json.dumps(res, indent=1))
    torch.save({"states": states, "norm": {k: [np.asarray(a).tolist() for a in v] for k, v in norm.items()},
                "physics_coef": phys.tolist()}, ROOT / f"data/models{TAG}.pt")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--models", default="ccnn,hgnn,tilenet,mlp")
    ap.add_argument("--drop-loc", action="store_true", help="diagnostic: density features only via the tile rank")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    global DROP_LOC, TAG
    DROP_LOC, TAG = a.drop_loc, a.tag
    run(a.epochs, a.seeds, a.models.split(","))


if __name__ == "__main__":
    main()
