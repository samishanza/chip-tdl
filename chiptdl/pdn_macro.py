"""P2-H3 (Amendment 3, choices logged 2026-11-29): real-macro dose response on Die Studio's `dr_k{m}_p{p}` set.

    .venv/bin/python -m chiptdl.pdn_macro build     # index, PDN labels, complexes (k = 0 only), strap bases
    .venv/bin/python -m chiptdl.pdn_macro train     # retrain P2 cell + node_pe (seeds 0-4), check reproduction, predict
    .venv/bin/python -m chiptdl.pdn_macro stats     # data/ci_p2_macro.json (layouts; 20 um blocks as sensitivity)

m = macro count (0, 1, 2, 4), p = placement. The macro runs live only in data/macro_index.json and
data/macro_pdn_index.json, never in the training index, so they cannot reach a training split.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import torch

from chiptdl import pdn_base, pdn_dataset, pdn_stats, pdn_train as pt
from chiptdl.dataset import LEF, find_runs, macro_lefs
from chiptdl.layout import read_lef
from chiptdl.protocol import splits

ROOT = Path(__file__).resolve().parents[1]
from chiptdl.runs import root as _root
RUNS = _root("farmshare")
BATCH = "macro-dose"
IDX, PIDX = ROOT / "data/macro_index.json", ROOT / "data/macro_pdn_index.json"
TAG = ROOT / "data/preds/p2_macro"
KINDS = ("cell", "node_pe")
COUNTS = (0, 1, 2, 4)


def _m(design):
    return int(re.match(r"dr_k(\d+)_p(\d+)", design).group(1))


def build():
    runs = [r for r in find_runs(RUNS) if r["run"] == BATCH or r["run"].startswith(BATCH + "__")]
    for r in runs:  # one naming scheme for all 12 (find_runs gives one of them the bare batch name)
        r["run"] = f"{BATCH}__{Path(r['def']).parents[5 if r['def'].endswith('.def') else 1].name}"
        r["macros"], r["placement"] = _m(r["design"]), int(r["design"].rsplit("_p", 1)[1])
    main = {x["run"] for x in json.loads((ROOT / "data/index.json").read_text())["runs"]}
    assert not main & {r["run"] for r in runs}, "macro runs must not be in the training index"
    assert len(runs) == 12, f"expected 12 macro runs, found {len(runs)}"
    IDX.write_text(json.dumps({"source": str(RUNS / BATCH), "runs": runs}, indent=1))
    macros = read_lef(LEF, *macro_lefs())
    recs = []
    for r in runs:
        rec = pdn_dataset.one(r, macros)
        rec.update(macros_n=r["macros"], placement=r["placement"])
        if "skip" not in rec:
            meta = pt.prep_one(r, 0, macros, {})
            st = pdn_base.one(pt.CX / f"{r['run']}_k0.npz")
            rec.update(b1=meta["b1"], faces=meta["F"], b1b2=meta["b1b2"], base_nmae_pct=st["base_nmae_pct"])
        recs.append(rec)
        print(json.dumps({k: rec.get(k) for k in ("run", "design", "nodes", "b1", "faces", "worst_uV", "psm_worst_uV",
                                                   "worst_ratio", "kcl_rel", "base_nmae_pct", "skip")}), flush=True)
    PIDX.write_text(json.dumps({"runs": recs}, indent=1))


def train(epochs=40, seeds=5):
    pt.CFG = pt.TRACK["p2"]
    idx = json.loads((ROOT / "data/index.json").read_text())["runs"]
    sets = pt.items({"train", "val", "test"}, splits(idx))
    tr, va = sets["train"], sets["val"]
    tun = json.loads((ROOT / "data/p2_tuning.json").read_text())
    ref = json.loads((ROOT / "data/results_p2_main.json").read_text())
    main_tag = ROOT / "data/preds/p2_main"
    main_sets = json.loads((main_tag / "sets.json").read_text())
    macro = [r for r in json.loads(PIDX.read_text())["runs"] if "skip" not in r]
    TAG.mkdir(parents=True, exist_ok=True)
    rep = json.loads((ROOT / "data/results_p2_macro.json").read_text()) if (ROOT / "data/results_p2_macro.json").exists() else {}

    def target(L):
        return pt.n_params(pt.build("cell", pt.dims("cell"), L, resid=True))
    for kind in KINDS:
        lr, L = tun[kind]["lr"], tun[kind]["layers"]
        for s in range(seeds):
            if (TAG / f"{kind}_s{s}.npz").exists():
                continue
            t = time.time()
            m, vl, cache = pt.train_one(kind, lr, L, s, epochs, tr, va, target(L))
            old = np.load(main_tag / f"{kind}_s{s}.npz")
            diffs = []
            preds = {}
            with torch.no_grad():
                for runs in main_sets.values():  # reproduction check on the saved P2 test predictions, k = 0
                    for r in runs:
                        key = f"{r}_k0"
                        p = m(cache.get(r, 0)).numpy()
                        diffs.append(float(np.abs(p - old[key]).max() / max(np.abs(old[key]).max(), 1e-30)))
                for r in macro:
                    preds[f"{r['run']}_k0"] = m(cache.get(r["run"], 0)).numpy()
            np.savez_compressed(TAG / f"{kind}_s{s}.npz", **preds)
            ref_vl = ref["models"][kind]["seeds"][s]["val"]
            rep.setdefault(kind, {})[str(s)] = {"val": vl, "ref_val": ref_vl, "max_rel_pred_diff": max(diffs),
                                                "s": round(time.time() - t)}
            (ROOT / "data/results_p2_macro.json").write_text(json.dumps(rep, indent=1))
            print(f"{kind} s{s} val {vl:.4f} (P2 {ref_vl:.4f}) max rel pred diff {max(diffs):.2e} {time.time() - t:.0f}s",
                  flush=True)
    tru, base = {}, {}
    for r in macro:
        key = f"{r['run']}_k0"
        z = np.load(pt.CX / f"{key}.npz")
        itot = float(z["inj"].sum())
        tru[key] = z["drop"] / itot
        base[key] = np.load(pt.BASE / f"{key}.npz")["base"] / itot
    np.savez_compressed(TAG / "truth.npz", **tru)
    np.savez_compressed(TAG / "strap_base_s0.npz", **base)
    sets_ = {f"macro/m{c}": [r["run"] for r in macro if r["macros_n"] == c] for c in COUNTS}
    (TAG / "sets.json").write_text(json.dumps(sets_))


def stats(draws=1000):
    pdn_stats.TAG = TAG
    pdn_stats.PAIRS = (("cell", "node_pe"), ("cell", "strap_base"), ("node_pe", "strap_base"))
    out = {"draws": draws}
    for mode, blocks in (("layout", False), ("block", True)):
        res = pdn_stats.run(draws, blocks=blocks, keep_boot=True)
        h3 = {}
        for name in ("cur_nmae_pct", "cur_top10_f1", "drop_nmae_pct", "hot_top10_f1"):
            pts = [res["sets"][f"macro/m{c}|k0"]["gaps"]["cell-node_pe"][name][0] for c in COUNTS]
            rho = float(np.corrcoef(np.argsort(np.argsort(COUNTS)), np.argsort(np.argsort(pts)))[0, 1])
            key = f"cell-node_pe|{name}"
            diff = res["sets"]["macro/m4|k0"]["_boot"][key] - res["sets"]["macro/m0|k0"]["_boot"][key]
            lo, hi = np.percentile(diff, [2.5, 97.5])
            h3[name] = {"gap_by_m": pts, "spearman": round(rho, 3),
                        "m4_minus_m0": [round(pts[-1] - pts[0], 4), round(float(lo), 4), round(float(hi), 4)]}
        for v in res["sets"].values():
            v.pop("_boot")
        out[mode] = {"sets": res["sets"], "P2-H3": h3}
    (ROOT / "data/ci_p2_macro.json").write_text(json.dumps(out, indent=1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "train", "stats"])
    ap.add_argument("--draws", type=int, default=1000)
    a = ap.parse_args()
    if a.cmd == "build":
        build()
    elif a.cmd == "train":
        train()
    else:
        out = stats(a.draws)
        for mode in ("layout", "block"):
            print("==", mode)
            for s, r in out[mode]["sets"].items():
                print(f"  {s} n={r['units']} {r['unit']}")
                for kind, ms in r["models"].items():
                    print(f"    {kind:10s} cur {ms['cur_nmae_pct']}  f1 {ms['cur_top10_f1']}")
                for g, ms in r["gaps"].items():
                    print(f"    gap {g:20s} cur {ms['cur_nmae_pct']}  f1 {ms['cur_top10_f1']}")
            print("  P2-H3", json.dumps(out[mode]["P2-H3"], indent=1))


if __name__ == "__main__":
    main()
