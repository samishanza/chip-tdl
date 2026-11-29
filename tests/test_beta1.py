"""v2 hole rule (chiptdl.beta1): toy grids, and the committed v1 values (tests/fixtures/beta1_v1.json)."""
import json
from pathlib import Path

import numpy as np
import pytest

from chiptdl import beta1 as B, pdn, pdn_complex as pc

ROOT = Path(__file__).resolve().parents[1]
FIX = json.loads((ROOT / "tests/fixtures/beta1_v1.json").read_text())


def grid(n=4, drop_edges=(), drop_nodes=()):
    """n x n lattice; horizontal edges on met1 (kind 0), vertical on met4 (kind 3). Edges/nodes given as coordinates."""
    pts = [(x, y) for y in range(n) for x in range(n)]
    keep = [p for p in pts if p not in set(drop_nodes)]
    id_ = {p: i for i, p in enumerate(keep)}
    nodes = np.array([(0, x, y) for x, y in keep], float)
    e, k = [], []
    for x, y in keep:
        for (dx, dy), kind in (((1, 0), 0), ((0, 1), 3)):
            q = (x + dx, y + dy)
            if q in id_ and ((x, y), q) not in set(drop_edges):
                e.append((id_[(x, y)], id_[q])), k.append(kind)
    e = np.array(e)
    inj = np.full(len(nodes), 1e-4)
    src = np.zeros(len(nodes), bool)
    src[0], inj[0] = True, 0
    ones = np.ones(len(e))
    return pdn.PDN("VDD", nodes, e, ones, np.array(k), ones, ones, inj, src)


def test_regular_grid_has_no_hole():
    r = B.beta1(grid(5))
    assert r["b1"] == 0 and r["faces"] == 16 and r["filled"] == 16 and r["planar_gap"] == 0


def test_cut_strap_segment_is_a_hole():
    # removing one vertical segment merges two cells into a 2x1 face that a vertical lattice line (x = 2) crosses
    r = B.beta1(grid(4, drop_edges=[((2, 1), (2, 2))]), holes=True)
    assert r["b1"] == 1 and r["holes"][0]["reason"] == "missing_v"


def test_mid_die_cutout_is_a_hole():
    # removing the centre node of a 5x5 grid merges 4 cells: one hole (macro cutout or a PDN cut rectangle alike)
    r = B.beta1(grid(5, drop_nodes=[(2, 2)]))
    assert r["b1"] == 1 and r["faces"] == 13


def test_edge_cutout_counts_like_mid_die():
    # rails y = 1, 2 cut over x in [0, 1] (they continue only to the right): the merged left face is still a hole
    r = B.beta1(grid(4, drop_edges=[((0, 1), (1, 1)), ((0, 2), (1, 2))]))
    assert r["b1"] == 1


def test_rule_ignores_macro_rectangles():
    # the v2 rule never reads design intent: a macro rectangle over an intact cell does not open it
    p = grid(4)
    cx = pc.faces(p, [(1.1, 1.1, 1.9, 1.9, {"met1"})])
    filled, _ = B.classify(cx)
    assert filled.all() and B.beta1(p)["b1"] == 0


def test_v1_fixture_invariants():
    runs = FIX["runs"].values()
    assert len(FIX["runs"]) == 122 and FIX["rule"] == B.RULE
    for r in runs:
        assert r["old_holes_filled_by_v2"] == 0  # every old-rule hole is a v2 hole
        if r["design"] in ("mac8", "ws2x2", "ws3x3", "ws4x4", "ws8x8", "ws16x16", "array4x4") or r["design"].startswith("dr_k0"):
            assert r["b1"] == 0  # no macro: regular mesh
    by_m = {}
    for r in runs:
        if r["design"].startswith("dr_k"):
            by_m.setdefault(int(r["design"][4]), []).append(r["b1"])
    assert max(by_m[0]) < min(by_m[1]) and max(by_m[1]) < min(by_m[2]) and max(by_m[2]) < min(by_m[4])


@pytest.mark.parametrize("run", sorted(FIX["runs"]))
def test_v1_values_reproduce(run):
    f = ROOT / f"data/pdn/{run}.npz"
    if not f.exists():
        pytest.skip("v1 labels not present (data/ is not in git)")
    r = B.beta1(B.load_npz(f))
    exp = FIX["runs"][run]
    assert (r["b1"], r["b1_skel"], r["faces"], r["filled"]) == (exp["b1"], exp["b1_skel"], exp["faces"], exp["filled"])


# --- Amendment 6 (2026-11-29): D3 blockages and the two kinds of strap removal ---------------------------------------

def test_d3_rail_blockage_over_logic_is_a_hole():
    # D3: met1 rails y = 1, 2 interrupted over x in [1, 2] by a routing blockage, no macro: counts like a macro cutout
    r = B.beta1(grid(5, drop_edges=[((1, 1), (2, 1)), ((1, 2), (2, 2))]), holes=True)
    assert r["b1"] == 1 and r["holes"][0]["reason"] == "missing_h"


def test_whole_strap_removal_is_not_a_hole():
    # removing a strap along its whole length leaves no lattice line at that x: larger filled faces, b1 = 0
    r = B.beta1(grid(4, drop_edges=[((2, y), (2, y + 1)) for y in range(3)]))
    assert r["b1"] == 0 and r["faces"] == 6 and r["filled"] == 6


V1_RUN = ROOT / "data/pdn/macro-dose__20261129T051417Z-dr_k0_p0-sky130.npz"


def _v1_cut(kind):
    """dr_k0_p0 (no macro) with one cut: 'segment' = the met4 strap at the middle x between two adjacent met5
    crossings (the strap-removal design), 'whole' = that strap die-wide, 'd3' = met1 rails over a 20 um box."""
    p = B.load_npz(V1_RUN)
    n, e, k = p.nodes, p.edges, np.asarray(p.kind)
    a, b = n[e[:, 0], 1:], n[e[:, 1], 1:]
    xs4 = np.unique(np.round(a[k == 3, 0], 3))
    ys5 = np.unique(np.round(a[k == 4, 1], 3))
    x0, x1 = xs4[len(xs4) // 2], xs4[len(xs4) // 2 + 1]
    y0, y1 = ys5[len(ys5) // 2], ys5[len(ys5) // 2 + 1]
    ex = np.round(a[:, 0], 3)
    lo, hi = np.minimum(a[:, 1], b[:, 1]), np.maximum(a[:, 1], b[:, 1])
    mid = (a + b) / 2
    drop = {"segment": (k == 3) & (ex == x0) & (lo >= y0 - 1e-3) & (hi <= y1 + 1e-3),
            "whole": (k == 3) & (ex == x0),
            "d3": (k == 0) & (np.abs(mid[:, 0] - (x0 + x1) / 2) < 10) & (np.abs(mid[:, 1] - (y0 + y1) / 2) < 10)}[kind]
    keep = ~drop
    q = pdn.PDN(p.net, n, e[keep], p.g[keep], k[keep], p.length[keep], p.width[keep], p.inj, p.src)
    return B.beta1(q, holes=True)


@pytest.mark.parametrize("kind,b1,reason", [("segment", 6, "missing_v"), ("whole", 0, None), ("d3", 1, "missing_h")])
def test_v1_grid_cuts(kind, b1, reason):
    if not V1_RUN.exists():
        pytest.skip("v1 labels not present (data/ is not in git)")
    r = _v1_cut(kind)
    assert r["b1"] == b1 and r["planar_gap"] == 0 and r["lift_failed"] == 0
    assert {h["reason"] for h in r["holes"]} == ({reason} if reason else set())
