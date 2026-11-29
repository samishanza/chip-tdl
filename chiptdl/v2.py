"""v2 replication of P2-H1 / P2-H2 (docs/research/2026-11-29-v2-replication-preregistration.md).

    .venv/bin/python -m chiptdl.v2 index              # data/v2/index.json (one run per unit, roles for options A and B)
    .venv/bin/python -m chiptdl.v2 build [--workers 3]  # labels, complexes k=0-4, strap bases; dedup -> data/v2/splits.json
    .venv/bin/python -m chiptdl.v2 tasks              # data/v2/tasks.json: task 0 = platform check, 1-80 = models
    .venv/bin/python -m chiptdl.v2 train --task N     # one Slurm array task (FarmShare)

Option B (P2's roles) is confirmatory; option A (hash split on every small design) is secondary with no claims.
Every model saves weights, a config JSON (seed, settings, run-list hashes, commit, versions, host), val loss and
test predictions for every k.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import socket
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT / "data/v2"
from chiptdl.runs import resolve, root as _root
RUNS = _root("github")
WS_SMALL = ("ws2x2", "ws3x3", "ws4x4")
OPTIONS = ("B", "A")
KINDS = ("node", "node_pe", "cell", "cell_scr")
SEEDS = range(10)
EPOCHS = 40


def role(design, settings, opt):
    from chiptdl.protocol import UNSEEN, unit_hash
    if design in UNSEEN:
        return ["test", f"{design}/unseen_design"]
    if design == "mac8" or (opt == "A" and design in WS_SMALL):
        u = unit_hash(design, settings)
        r = "train" if u < 0.70 else "val" if u < 0.80 else "test"
        return [r, f"{design}/in_family" if r == "test" else r]
    return ["train", "train"]


def _sha1(path, n=1 << 20):
    h = hashlib.sha1()
    with open(path, "rb") as fh:
        while b := fh.read(n):
            h.update(b)
    return h.hexdigest()


def index():
    from chiptdl.dataset import find_runs
    from chiptdl.pdn_dataset import locate
    units, skipped = {}, []
    for r in sorted(find_runs(RUNS), key=lambda r: r["run"]):
        ex, _ = locate(resolve(r["def"]))
        if not (ex / "instance_power.txt").exists():
            skipped.append({"run": r["run"], "design": r["design"], "skip": "no die_extract instance_power"})
            continue
        key = (r["design"], json.dumps(r["settings"], sort_keys=True))
        if key in units:
            units[key]["repeats"].append({"run": r["run"], "def": r["def"]})
        else:
            units[key] = {**r, "repeats": [], "roles": {o: role(r["design"], r["settings"], o) for o in OPTIONS}}
    for u in units.values():  # are repeats of a unit identical layouts? (reported only)
        if u["repeats"]:
            h0 = _sha1(resolve(u["def"]))
            for rp in u["repeats"]:
                rp["def_identical"] = _sha1(resolve(rp["def"])) == h0
    V2.mkdir(parents=True, exist_ok=True)
    out = {"source": str(RUNS), "runs_found": sum(1 + len(u["repeats"]) for u in units.values()) + len(skipped),
           "units": list(units.values()), "skipped": skipped}
    (V2 / "index.json").write_text(json.dumps(out, indent=1))
    print(f"{out['runs_found']} runs, {len(units)} units, {len(skipped)} skipped; repeats with identical DEF: "
          f"{sum(rp['def_identical'] for u in units.values() for rp in u['repeats'])}/"
          f"{sum(len(u['repeats']) for u in units.values())}")
    return out


def _build_one(r):
    from chiptdl import pdn_base, pdn_dataset, pdn_train as pt
    from chiptdl.dataset import LEF, macro_lefs
    from chiptdl.layout import read_lef
    t = time.time()
    macros = read_lef(LEF, *macro_lefs())
    lab = ROOT / f"data/pdn/{r['run']}.npz"
    rec = {"run": r["run"], "design": r["design"], "reused": lab.exists()}
    if not lab.exists():
        res = pdn_dataset.one(r, macros)
        if "skip" in res:
            return {**rec, "skip": res["skip"]}
        rec.update({k: res.get(k) for k in ("nodes", "edges", "worst_uV", "psm_worst_uV", "worst_ratio", "heatmap_r",
                                            "kcl_rel")})
    cache = {}
    for k in range(5):
        meta = pt.prep_one(r, k, macros, cache)
        if not (pt.BASE / f"{r['run']}_k{k}.npz").exists():
            pt.BASE.mkdir(parents=True, exist_ok=True)
            pdn_base.one(pt.CX / f"{r['run']}_k{k}.npz")
        if k == 0:
            rec.update(V=meta["V"], b1_k0=meta["b1"])
    z = np.load(lab)
    rec["layout_sha1"] = hashlib.sha1(np.ascontiguousarray(z["nodes"]).tobytes()
                                      + np.ascontiguousarray(z["inj"]).tobytes()).hexdigest()
    rec["s"] = round(time.time() - t, 1)
    return rec


def build(workers=3):
    idx = json.loads((V2 / "index.json").read_text())
    units = idx["units"]
    recs = []
    with ProcessPoolExecutor(workers) as ex:
        for i, rec in enumerate(ex.map(_build_one, units, chunksize=1)):
            recs.append(rec)
            if i % 25 == 0 or "skip" in rec:
                print(i, rec["run"], rec["design"], rec.get("skip", ""), rec.get("s"), flush=True)
    (V2 / "pdn_index.json").write_text(json.dumps({"runs": recs}, indent=1))
    by = {r["run"]: r for r in recs}
    # dedup across units: identical layouts may not sit in val/test next to a copy elsewhere
    groups = {}
    for u in units:
        rec = by[u["run"]]
        if "skip" not in rec:
            groups.setdefault(rec["layout_sha1"], []).append(u)
    splits, dups = {}, []
    for o in OPTIONS:
        sp = {}
        for g in groups.values():
            g = sorted(g, key=lambda u: u["run"])
            has_train = any(u["roles"][o][0] == "train" for u in g)
            kept_eval = False
            for u in g:
                ro = u["roles"][o]
                if ro[0] == "train":
                    sp[u["run"]] = ro
                elif has_train or kept_eval:
                    sp[u["run"]] = ["dup", ro[1]]
                    dups.append({"option": o, "run": u["run"], "design": u["design"], "was": ro,
                                 "group": [x["run"] for x in g]})
                else:
                    sp[u["run"]], kept_eval = ro, True
        splits[o] = sp
    (V2 / "splits.json").write_text(json.dumps({"splits": splits, "dups": dups}, indent=1))
    for o in OPTIONS:
        c = {}
        for run, (ro, s) in splits[o].items():
            key = f"{ro}:{by[run]['design']}"
            c[key] = c.get(key, 0) + 1
        print(o, dict(sorted(c.items())))
    print("dups", len(dups), "skipped at build", sum("skip" in r for r in recs))


def sets(opt):
    sp = json.loads((V2 / "splits.json").read_text())["splits"][opt]
    tr = sorted(r for r, (ro, _) in sp.items() if ro == "train")
    va = sorted(r for r, (ro, _) in sp.items() if ro == "val")
    tests = {}
    for r, (ro, s) in sorted(sp.items()):
        if ro == "test":
            tests.setdefault(s, []).append(r)
    return tr, va, tests


def tasks():
    t = [{"task": 0, "what": "platform_check", "kind": "cell", "seed": 0}]
    for o in OPTIONS:
        for kind in KINDS:
            for s in SEEDS:
                t.append({"task": len(t), "what": "model", "option": o, "kind": kind, "seed": s})
    (V2 / "tasks.json").write_text(json.dumps(t, indent=1))
    return t


def _lhash(xs):
    return hashlib.sha1("\n".join(xs).encode()).hexdigest()


def _env():
    import scipy
    import torch
    commit = (V2 / "COMMIT").read_text().strip() if (V2 / "COMMIT").exists() else "unknown"
    return {"commit": commit, "python": sys.version.split()[0], "torch": torch.__version__, "numpy": np.__version__,
            "scipy": scipy.__version__, "platform": platform.platform(), "host": socket.gethostname(),
            "torch_threads": torch.get_num_threads()}


def train(task):
    import torch
    from chiptdl import pdn_train as pt
    from chiptdl.protocol import splits as p2_splits
    pt.CFG = pt.TRACK["p2"]
    spec = json.loads((V2 / "tasks.json").read_text())[task]
    tun = json.loads((ROOT / "data/p2_tuning.json").read_text())
    kind, seed = spec["kind"], spec["seed"]
    lr, L = tun[kind]["lr"], tun[kind]["layers"]
    if spec["what"] == "platform_check":
        idx = json.loads((ROOT / "data/index.json").read_text())["runs"]
        s_ = pt.items({"train", "val", "test"}, p2_splits(idx))
        tr, va = s_["train"], s_["val"]
        tests = {k: v for k, v in s_.items() if k not in ("train", "val")}
        tag, name = V2 / "platform_check", "p2_cell_s0"
    else:
        tr, va, tests = sets(spec["option"])
        tag, name = V2 / f"opt{spec['option']}", f"{kind}_s{seed}"
    (tag / "models").mkdir(parents=True, exist_ok=True)
    (tag / "preds").mkdir(parents=True, exist_ok=True)
    target = pt.n_params(pt.build("cell", pt.dims("cell"), L, resid=True))
    t = time.time()
    m, vl, cache = pt.train_one(kind, lr, L, seed, EPOCHS, tr, va, target)
    train_s = time.time() - t
    preds, times = {}, {}
    with torch.no_grad():
        for runs in tests.values():
            for r in runs:
                for k in pt.KS:
                    g = cache.get(r, k)
                    t0 = time.time()
                    preds[f"{r}_k{k}"] = m(g).numpy()
                    times[f"{r}_k{k}"] = time.time() - t0
    torch.save(m.state_dict(), tag / "models" / f"{name}.pt")
    np.savez_compressed(tag / "preds" / f"{name}.npz", **preds)
    cfg = {**spec, "lr": lr, "layers": L, "epochs": EPOCHS, "params": pt.n_params(m), "target_params": target,
           "weight_decay": 1e-4, "clip": 1.0, "ks": list(pt.KS), "val_loss": vl, "train_s": round(train_s),
           "train_runs": len(tr), "val_runs": len(va), "train_sha1": _lhash(tr), "val_sha1": _lhash(va),
           "tests": {k: len(v) for k, v in tests.items()}, "infer_s": times, **_env()}
    if spec["what"] == "platform_check":
        ref = json.loads((ROOT / "data/results_p2_main.json").read_text())["models"]["cell"]["seeds"][0]["val"]
        old = np.load(ROOT / "data/preds/p2_main/cell_s0.npz")
        cfg["p2_val"] = ref
        cfg["max_rel_pred_diff_vs_p2"] = max(float(np.abs(v - old[k]).max() / max(np.abs(old[k]).max(), 1e-30))
                                             for k, v in preds.items() if k in old)
    (tag / "models" / f"{name}.json").write_text(json.dumps(cfg, indent=1))
    print(json.dumps({k: cfg[k] for k in ("task", "what", "kind", "seed", "val_loss", "train_s")}), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["index", "build", "tasks", "train"])
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--task", type=int)
    a = ap.parse_args()
    {"index": index, "build": lambda: build(a.workers), "tasks": tasks, "train": lambda: train(a.task)}[a.cmd]()


if __name__ == "__main__":
    main()
