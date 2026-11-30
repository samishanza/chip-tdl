"""Build PDN labels for every indexed run: data/pdn/<run>.npz and data/pdn_index.json (agreement with OpenROAD PSM).

    .venv/bin/python -m chiptdl.pdn_dataset [--only design,...] [--macro-pins]

--macro-pins (Amendment 9; required for every label built from now on) adds each hard macro's power pin as a wire and
draws the macro's current there. b1_skeleton is then computed without the pin pieces (pdn.without_pins).

Per run it records the grid size, Betti numbers of the 1-skeleton, the injected current, the power not attached
(hard macros), our worst / mean drop, PSM's worst / average drop, the Pearson r between our per-tile max met1 drop and
PSM's met1 IR-drop heatmap, the exact-solve time and the KCL residual. Runs without die_extract outputs are listed
with a reason and skipped.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from chiptdl import pdn
from chiptdl.dataset import LEF, macro_lefs
from chiptdl.layout import read_lef

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/pdn"


def locate(def_path: str):
    """die_extract report dir and log for a run, from its DEF path (full ORFS tree or FarmShare slim/)."""
    d = Path(def_path)
    if d.parent.name == "slim":  # <run>/slim/6_final.def.gz; reports stay under <run>/orfs/
        base = next(iter(d.parents[1].glob("orfs/reports/*/*/base")), None)
        if base is None:
            return d.parent / "missing", d.parent / "missing.log"
        orfs, plat, design = base.parents[3], base.parent.parent.name, base.parent.name
    else:
        base = d.parent  # .../orfs/results/<plat>/<design>/base
        orfs = base.parents[3]
        plat, design = base.parent.parent.name, base.parent.name
    ex = orfs / "reports" / plat / design / "base" / "die_extract"
    log = orfs / "logs" / plat / design / "base" / "die_extract.log"
    return ex, log


def one(r, macros, macro_pins=False):
    from chiptdl.runs import resolve
    d = resolve(r["def"])
    ex, log = locate(d)
    if not (ex / "instance_power.txt").exists():
        return {"run": r["run"], "design": r["design"], "skip": "no die_extract instance_power"}
    t0 = time.time()
    p, dropped = pdn.build(d, ex / "instance_power.txt", macros, macro_pins=macro_pins)
    t1 = time.time()
    pdn.solve(p)
    t2 = time.time()
    b0, b1 = pdn.betti(pdn.without_pins(p))
    n_comp, lab = pdn.components(p)
    floating = int(sum(1 for c in range(n_comp) if not p.src[lab == c].any()))
    rec = {"run": r["run"], "design": r["design"], "settings": r["settings"], "nodes": len(p.nodes),
           "edges": len(p.edges), "sources": int(p.src.sum()), "taps": int((p.inj > 0).sum()), "b0": int(b0),
           "b1_skeleton": int(b1), "floating_components": floating, "i_total_mA": 1e3 * float(p.inj.sum()),
           "i_unattached_mA": 1e3 * float(dropped), "worst_uV": 1e6 * float(p.drop.max()),
           "mean_uV": 1e6 * float(p.drop.mean()), "kcl_rel": pdn.kcl_residual(p), "build_s": round(t1 - t0, 2),
           "solve_s": round(t2 - t1, 3), "macro_pins": bool(macro_pins),
           "pin_pieces": 0 if p.pin is None else int(p.pin.sum())}
    if log.exists() and (rep := pdn.psm_report(log)):
        rec["psm_worst_uV"], rec["psm_avg_uV"] = 1e6 * rep[0], 1e6 * rep[1]
        rec["worst_ratio"] = rec["worst_uV"] / max(rec["psm_worst_uV"], 1e-12)
    hm = pdn.read_heatmap(ex / "heatmap_IRDrop.csv") if (ex / "heatmap_IRDrop.csv").exists() else {}
    om = pdn.tile_map(p)
    ks = [k for k in hm if k in om]
    if len(ks) > 2:
        a, b = np.array([hm[k] for k in ks]), np.array([om[k] for k in ks])
        rec["heatmap_tiles"], rec["heatmap_r"] = len(ks), float(np.corrcoef(a, b)[0, 1])
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{r['run']}.npz", nodes=p.nodes, edges=p.edges, g=p.g, kind=p.kind, length=p.length,
                        width=p.width, inj=p.inj, src=p.src, drop=p.drop, cur=p.cur,
                        **({} if p.pin is None else {"pin": p.pin}))
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--macro-pins", action="store_true", help="Amendment 9 label definition (all new labels)")
    a = ap.parse_args()
    idx = json.loads((ROOT / "data/index.json").read_text())
    only = set(filter(None, a.only.split(",")))
    macros = read_lef(LEF, *macro_lefs())
    recs = []
    for r in idx["runs"]:
        if only and r["design"] not in only:
            continue
        rec = one(r, macros, a.macro_pins)
        recs.append(rec)
        if "skip" in rec:
            print(rec["run"], rec["design"], "SKIP", rec["skip"], flush=True)
        else:
            print(f"{rec['run']} {rec['design']:8s} V {rec['nodes']:7d} E {rec['edges']:7d} b1 {rec['b1_skeleton']:6d} "
                  f"worst {rec['worst_uV']:7.2f} uV  psm {rec.get('psm_worst_uV', float('nan')):7.2f}  "
                  f"r {rec.get('heatmap_r', float('nan')):.3f}  solve {rec['solve_s']} s", flush=True)
    (ROOT / "data/pdn_index.json").write_text(json.dumps({"die_studio_commit": idx.get("die_studio_commit"),
                                                          "runs": recs}, indent=1))


if __name__ == "__main__":
    main()
