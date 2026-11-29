"""Build one complex per Die Studio run (data/complexes/<run>.pkl) and an index (data/index.json).

    .venv/bin/python -m chiptdl.dataset [--runs <dir>; default: github root in runs.json] [--workers 3]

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
        if not r.is_dir():
            continue
        # Every run folder in the batch. Before 2026-11-29 only one per batch was read: the first DEF in glob order
        # (data/index.json still holds only those). That run keeps the batch name, so existing run ids still point at
        # the same layout; the others are named batch__run.
        legacy = next(iter(r.glob("*/orfs/results/*/*/base/6_final.def")), None)
        legacy = legacy.parents[5] if legacy else None
        for rd in sorted(x for x in r.iterdir() if x.is_dir()):
            first = rd == legacy if legacy else False
            full = list(rd.glob("orfs/results/*/*/base/6_final.def"))
            d = full[0] if full else rd / "slim/6_final.def.gz"
            if not d.exists():
                continue
            run = _run(r, rd, d, first)
            if run:
                runs.append(run)
    return runs


def _run(r: Path, rd: Path, d: Path, first: bool) -> dict | None:
    s = d.with_suffix(".spef") if d.suffix == ".def" else d.parent / "6_final.spef.gz"
    if not s.exists():
        return None
    if not (rd / "manifest.json").exists():
        return None
    man = json.loads((rd / "manifest.json").read_text())
    des = man.get("design")
    des = des.get("name") if isinstance(des, dict) else des
    if not des and d.suffix == ".gz":
        des = next(iter(rd.glob("orfs/reports/*/*/base")), d).parent.name
    par = man.get("parameters") or {}
    name = r.name if first else f"{r.name}__{rd.name}"  # used as a filename, so no "/"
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
    from chiptdl.runs import resolve
    L = read_def(resolve(r["def"]))
    macros = read_lef(LEF, *macro_lefs())
    g = build(L, read_spef(resolve(r["spef"])), macros)
    g = add3d(g, L, read_special_rects(resolve(r["def"])), read_tech_lef(TLEF), macros)
    with open(out, "wb") as fh:
        pickle.dump(g, fh, protocol=5)
    meta = {"voxels": int(g["vox_x"].shape[0]), "cells": int(g["cell_x"].shape[0]), "nets": int(g["net_x"].shape[0]), "tiles": int(g["tile_x"].shape[0]),
            "build_s": round(time.time() - t0, 1)}
    (OUT / f"{r['run']}.json").write_text(json.dumps(meta))
    return {**r, **meta}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=None)  # default: the github root in runs.json
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    from chiptdl.runs import root
    runs = find_runs(Path(a.runs) if a.runs else root("github"))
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
