"""Track P complex: faces of a toy grid, B1 B2 = 0, holes, cutouts."""
import numpy as np

from chiptdl import pdn, pdn_complex as pc


def grid(n=4, layer=0):
    nodes = np.array([(layer, x, y) for y in range(n) for x in range(n)], float)
    e = []
    for y in range(n):
        for x in range(n):
            i = y * n + x
            if x + 1 < n:
                e.append((i, i + 1))
            if y + 1 < n:
                e.append((i, i + n))
    e = np.array(e)
    inj = np.full(len(nodes), 1e-4)
    src = np.zeros(len(nodes), bool)
    src[0] = True
    inj[0] = 0
    return pdn.PDN("VDD", nodes, e, np.ones(len(e)), np.zeros(len(e), int), np.ones(len(e)), np.ones(len(e)), inj, src)


def test_faces_of_grid():
    cx = pc.faces(grid(4))
    assert len(cx.faces) == 9 and cx.planar_gap == 0 and cx.b1 == 0 and pc.check(cx) == 0.0
    assert all(len(es) == 4 for es, _ in cx.faces)


def test_hole_is_unfilled():
    # the centre face (1..2, 1..2) lies in a macro obstructing met1: one hole
    cx = pc.faces(grid(4), [(1.1, 1.1, 1.9, 1.9, {"met1"})])
    assert cx.b1 == 1 and int(cx.filled.sum()) == 8
    # an obstruction on another layer does not open it
    assert pc.faces(grid(4), [(1.1, 1.1, 1.9, 1.9, {"met4"})]).b1 == 0


def test_two_layer_lift():
    # a rail pair on met1 joined by two met4 straps through vias: one face, whose boundary includes the vias
    nodes = np.array([(0, 0, 0), (0, 1, 0), (3, 0, 0), (3, 1, 0), (0, 0, 1), (0, 1, 1), (3, 0, 1), (3, 1, 1)], float)
    e = np.array([(0, 1), (4, 5), (2, 6), (3, 7), (0, 2), (1, 3), (4, 6), (5, 7)])
    kind = np.array([0, 0, 3, 3, 5, 5, 5, 5])  # wires met1, met4; vias
    p = pdn.PDN("VDD", nodes, e, np.ones(8), kind, np.ones(8), np.ones(8), np.zeros(8), np.zeros(8, bool))
    cx = pc.faces(p)
    assert len(cx.faces) == 1 and pc.check(cx) == 0.0 and cx.b1 == 0
    assert set(cx.faces[0][0]) == set(range(8))


def test_cutout_removes_and_resolves():
    p = pdn.solve(grid(6))
    q, removed = pc.cutout(p, [(1.5, 1.5, 3.5, 3.5)], layers=("met1",))
    assert len(q.nodes) == 36 - 4 and removed > 0
    pdn.solve(q)
    assert pdn.kcl_residual(q) < 1e-10
