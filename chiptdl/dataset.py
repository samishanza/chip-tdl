"""Build one complex per Die Studio run (data/complexes/<run>.pkl) and an index (data/index.json).

    .venv/bin/python -m chiptdl.dataset [--runs ~/die-studio/runs/github] [--workers 3]

Each run must have orfs/results/.../6_final.def and 6_final.spef. Evidence kept per run: Die Studio run id, design,
settings, the DEF/SPEF paths and sizes, and the Die Studio commit the parsers were checked against.
"""
from __future__ import annotations

import argparse
import json
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "complexes"
TLEF = ROOT / "external/die-studio/backend/pdk/sky130hd/sky130_fd_sc_hd.tlef"
LEF = ROOT / "external/die-studio/backend/pdk/sky130hd/sky130_fd_sc_hd_merged.lef.gz"


def macro_lefs() -> list[Path]:
    """Design macro abstracts (e.g. the CIM block): Die Studio's designs/*/macro/*.lef, newest copy first."""
    seen, out = set(), []
    for base in (Path.home() / "die-studio/designs", ROOT / "external/die-studio/designs"):
        for p in sorted(base.glob("*/macro/*.lef")):
            if p.name not in seen:
                seen.add(p.name), out.append(p)
    return out


def find_runs(base: Path) -> list[dict]:
    runs = []
    for r in sorted(base.iterdir()):
        # Actions: one run per batch dir, full ORFS tree. FarmShare: many runs per batch dir, DEF/SPEF gzipped in slim/
        full = list(r.glob("*/orfs/results/*/*/base/6_final.def"))
        for d in (full[:1] if full else sorted(r.glob("*/slim/6_final.def.gz"))):
            run = _run(r, d)
            if run:
                runs.append(run)
    return runs


def _run(r: Path, d: Path) -> dict | None:
    rd = d.parents[5] if d.suffix == ".def" else d.parents[1]  # the run folder holding manifest.json
    s = d.with_suffix(".spef") if d.suffix == ".def" else d.parent / "6_final.spef.gz"
    if not s.exists():
        return None
    mp = rd / "manifest.json" if (rd / "manifest.json").exists() else next(r.glob("*/manifest.json"))
    man = json.loads(mp.read_text())
    des = man.get("design")
    des = des.get("name") if isinstance(des, dict) else des
    if not des and d.suffix == ".gz":
        des = next(iter(rd.glob("orfs/reports/*/*/base")), d).parent.name
    par = man.get("parameters") or {}
    name = r.name if d.suffix == ".def" else f"{r.name}__{rd.name}"  # used as a filename, so no "/"
    return {"run": name, "design": des or d.parts[-3], "def": str(d), "spef": str(s),
            "settings": par.get("settings") or {"CLOCK_PERIOD": par.get("clock_period_ns")},
            "def_mb": round(d.stat().st_size / 1e6, 1), "spef_mb": round(s.stat().st_size / 1e6, 1)}


def _one(r: dict) -> dict:
    from chiptdl.complex import build
    from chiptdl.complex3d import add3d
    from chiptdl.layout import read_def, read_lef, read_special_rects, read_spef, read_tech_lef

    out = OUT / f"{r['run']}.pkl"
    if out.exists():
        return {**r, **json.loads((OUT / f"{r['run']}.json").read_text())}
    t0 = time.time()
    L = read_def(r["def"])
    macros = read_lef(LEF, *macro_lefs())
    g = build(L, read_spef(r["spef"]), macros)
    g = add3d(g, L, read_special_rects(r["def"]), read_tech_lef(TLEF), macros)
    with open(out, "wb") as fh:
        pickle.dump(g, fh, protocol=5)
    meta = {"voxels": int(g["vox_x"].shape[0]), "cells": int(g["cell_x"].shape[0]), "nets": int(g["net_x"].shape[0]), "tiles": int(g["tile_x"].shape[0]),
            "build_s": round(time.time() - t0, 1)}
    (OUT / f"{r['run']}.json").write_text(json.dumps(meta))
    return {**r, **meta}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(Path.home() / "die-studio/runs/github"))
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    runs = find_runs(Path(a.runs))
    if a.only:
        runs = [r for r in runs if r["design"] in a.only.split(",") or r["run"] in a.only.split(",")]
    runs.sort(key=lambda r: r["def_mb"])
    with ProcessPoolExecutor(a.workers) as ex:
        done = []
        for m in ex.map(_one, runs):
            done.append(m)
            print(m["run"], m["design"], m["nets"], "nets", m["tiles"], "tiles", m["build_s"], "s", flush=True)
    (ROOT / "data/index.json").write_text(json.dumps({"die_studio_commit": "d9379e2", "runs": done}, indent=1))


if __name__ == "__main__":
    main()
