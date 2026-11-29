"""The v2 hole rule (Amendment 5, fixed 2026-11-29 before any Die Studio v2 data): b1 of the extracted power grid.

b1 is computed from the extracted grid topology alone. It uses no macro footprints, LEF obstructions or design
intent, so a macro cutout and a power-grid cut rectangle are treated identically.

  1. The grid is the extracted PDN graph: wires and vias, with cell taps optional because they never change b1. Its
     faces are the bounded faces of the planar projection (`pdn_complex.faces`, called with no macro rectangles).
  2. Lattice lines: every y that carries a horizontal wire (any layer), and every x that carries a vertical wire (their
     wire extents are kept for reporting only).
  3. A face is **filled** only if it is a minimal mesh cell bounded by intact straps:
       (a) it is a rectangle in projection (polygon area = bounding-box area, relative tolerance 1e-6), and
       (b) no lattice line lies strictly inside it (more than EPS from its edges): no horizontal line's y inside
           (y1, y2) and no vertical line's x inside (x1, x2). A line counts wherever along its length its wire runs,
           so a rail or strap that exists anywhere in the grid but does not cross the face makes the face a hole.
           The face's position does not matter: a cutout in mid-die and one against the core edge are treated alike.
  4. Any cycle that does not bound a filled face is a hole: b1 = (E - V + b0) - (#filled faces). Faces whose
     boundary could not be lifted are not filled, so they count as holes. `planar_gap` must be 0 and is reported.

    .venv/bin/python -m chiptdl.beta1 --def 6_final.def[.gz] [--power instance_power.txt] [--holes]
    .venv/bin/python -m chiptdl.beta1 --npz data/pdn/<run>.npz

Prints JSON: b1, b1_skel, faces, filled, planar_gap, lift_failed, and optionally the hole list (bbox, reason).
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from chiptdl import pdn, pdn_complex as pc

EPS = 0.01  # um; grid coordinates are snapped to 1e-3 um
RECT_TOL = 1e-6
RULE = "v2-minimal-cell-2026-11-29"


def lattice_lines(p: pdn.PDN, snap=1e-3):
    """{'h': (ys, lo, hi), 'v': (xs, lo, hi)}: wire extent per lattice line, from wire edges (kind < 5)."""
    n, e = p.nodes, p.edges
    wire = np.asarray(p.kind) < 5
    a, b = n[e[:, 0], 1:], n[e[:, 1], 1:]
    out = {}
    for name, along, across in (("h", 0, 1), ("v", 1, 0)):
        m = wire & (np.abs(a[:, across] - b[:, across]) < snap) & (np.abs(a[:, along] - b[:, along]) >= snap)
        c = np.round(a[m, across] / snap).astype(np.int64)
        lo = np.minimum(a[m, along], b[m, along])
        hi = np.maximum(a[m, along], b[m, along])
        u, inv = np.unique(c, return_inverse=True)
        L = np.full(len(u), np.inf)
        H = np.full(len(u), -np.inf)
        np.minimum.at(L, inv, lo)
        np.maximum.at(H, inv, hi)
        out[name] = (u * snap, L, H)
    return out


def classify(cx: pc.Complex, lines=None):
    """Per face: (filled bool array, reason list). Reasons: '' (filled), 'not_rectangle', 'missing_h' (a horizontal
    lattice line lies inside), 'missing_v'."""
    lines = lines or lattice_lines(cx.p)
    bb = cx.face_bbox
    F = len(bb)
    filled = np.ones(F, bool)
    reason = [""] * F
    if F == 0:
        return filled, reason
    box_area = (bb[:, 2] - bb[:, 0]) * (bb[:, 3] - bb[:, 1])
    rect = np.abs(cx.face_area - box_area) <= RECT_TOL * np.maximum(box_area, 1e-12)
    ys, xs = lines["h"][0], lines["v"][0]
    for f in range(F):
        x1, y1, x2, y2 = bb[f]
        if not rect[f]:
            filled[f], reason[f] = False, "not_rectangle"
            continue
        i, j = np.searchsorted(ys, y1 + EPS, "right"), np.searchsorted(ys, y2 - EPS, "left")
        if i < j:
            filled[f], reason[f] = False, "missing_h"
            continue
        i, j = np.searchsorted(xs, x1 + EPS, "right"), np.searchsorted(xs, x2 - EPS, "left")
        if i < j:
            filled[f], reason[f] = False, "missing_v"
    return filled, reason


def complex_v2(p: pdn.PDN) -> pc.Complex:
    """The P2 complex with the v2 fill rule: same faces and B2 construction, `filled` replaced, b1 recomputed."""
    cx = pc.faces(p, ())
    cx.filled, _ = classify(cx)
    cx.b1 = cx.b1_skel - int(cx.filled.sum())
    return cx


def beta1(p: pdn.PDN, holes=False) -> dict:
    cx = pc.faces(p, ())
    filled, reason = classify(cx)
    out = {"rule": RULE, "b1": int(cx.b1_skel - filled.sum()), "b1_skel": int(cx.b1_skel), "b0": int(cx.b0),
           "faces": len(filled), "filled": int(filled.sum()), "planar_gap": int(cx.planar_gap),
           "lift_failed": int(cx.lift_failed)}
    if holes:
        out["holes"] = [{"bbox": [round(float(v), 3) for v in cx.face_bbox[f]], "reason": reason[f]}
                        for f in np.flatnonzero(~filled)]
    return out


def load_npz(path) -> pdn.PDN:
    z = np.load(path)
    return pdn.PDN("VDD", z["nodes"], z["edges"], z["g"], z["kind"], z["length"], z["width"], z["inj"], z["src"])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--def", dest="def_path")
    src.add_argument("--npz")
    ap.add_argument("--power", default=None, help="instance_power.txt (optional; taps do not change b1)")
    ap.add_argument("--net", default="VDD")
    ap.add_argument("--holes", action="store_true")
    a = ap.parse_args()
    if a.npz:
        p = load_npz(a.npz)
    else:
        from chiptdl.dataset import LEF, macro_lefs
        from chiptdl.layout import read_lef
        p, _ = pdn.build(a.def_path, a.power, read_lef(LEF, *macro_lefs()), net=a.net)
    print(json.dumps(beta1(p, a.holes), indent=1))


if __name__ == "__main__":
    main()
