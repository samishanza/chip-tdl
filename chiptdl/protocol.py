"""Round 3 protocol: stable splits, layout deduplication, and the leakage checks the pre-registration requires.

Splits
  - A unit is (design, settings). Its role is fixed by a hash threshold, so adding runs never moves existing units:
    mac8 units: sha1 -> [0, 1): < 0.70 train, < 0.80 val, else test ("mac8/in_family": unseen settings, seen design).
  - Whole designs held out ("unseen_design"): ws8x8, ws16x16 (unseen sizes of the ws generator) and cim16x4 (the only
    design with a macro). All other designs train.
Deduplication: two runs are duplicates when their placements are identical (same per-net features and labels hash);
only the first (by run id) is kept, so a layout cannot sit in two splits.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np

UNSEEN = ("ws8x8", "ws16x16", "cim16x4")


def unit_hash(design: str, settings: dict) -> float:
    h = hashlib.sha1((design + "|" + json.dumps(settings, sort_keys=True)).encode()).hexdigest()
    return int(h[:12], 16) / 16 ** 12


def layout_hash(g: dict) -> str:
    return hashlib.sha1(np.ascontiguousarray(g["net_x"]).tobytes() + np.ascontiguousarray(g["y"]).tobytes()).hexdigest()


def splits(index: list[dict], graphs: dict | None = None) -> dict[str, tuple[str, str]]:
    """run -> (split, set name); duplicates map to ("dup", ...) and are excluded everywhere."""
    out, seen = {}, {}
    for r in sorted(index, key=lambda r: r["run"]):
        if graphs is not None:
            h = layout_hash(graphs[r["run"]])
            if h in seen:
                out[r["run"]] = ("dup", f"duplicate of {seen[h]}")
                continue
            seen[h] = r["run"]
        d = r["design"]
        if d in UNSEEN:
            out[r["run"]] = ("test", f"{d}/unseen_design")
        elif d == "mac8":
            u = unit_hash(d, r["settings"])
            role = "train" if u < 0.70 else "val" if u < 0.80 else "test"
            out[r["run"]] = (role, "mac8/in_family" if role == "test" else role)
        else:
            out[r["run"]] = ("train", "train")
    return out


def check(index: list[dict], sp: dict) -> None:
    """Fails on a design held out as unseen appearing in train/val, or a (design, settings) unit in two splits."""
    roles: dict[tuple, set] = {}
    for r in index:
        s = sp[r["run"]][0]
        if s == "dup":
            continue
        roles.setdefault((r["design"], json.dumps(r["settings"], sort_keys=True)), set()).add(s)
        if r["design"] in UNSEEN:
            assert s == "test", f"{r['run']} of held-out design {r['design']} is in {s}"
    bad = {k: v for k, v in roles.items() if len(v) > 1}
    assert not bad, f"units in more than one split: {bad}"
