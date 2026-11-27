"""Round 3 checks: stable leakage-free splits, a degree-preserving scramble that really rewires, the hole control."""
import json

import numpy as np
import scipy.sparse as sp

from chiptdl import protocol
from chiptdl.r3 import control_targets, scramble, sym


def _index():
    rs = [{"run": f"m{i}", "design": "mac8", "settings": {"CLOCK_PERIOD": 5 + i}} for i in range(40)]
    rs += [{"run": "w8", "design": "ws8x8", "settings": {}}, {"run": "w4", "design": "ws4x4", "settings": {}}]
    return rs


def test_splits_stable_and_leak_free():
    idx = _index()
    a = protocol.splits(idx)
    protocol.check(idx, a)
    b = protocol.splits(idx + [{"run": "m99", "design": "mac8", "settings": {"CLOCK_PERIOD": 99}}])
    assert all(a[k] == b[k] for k in a)  # adding a run never moves an existing one
    assert a["w8"][0] == "test" and a["w4"][0] == "train"


def test_check_catches_leaks():
    idx = _index()
    bad = protocol.splits(idx)
    bad["w8"] = ("train", "train")
    try:
        protocol.check(idx, bad)
        raise AssertionError("leak not caught")
    except AssertionError as e:
        assert "held-out" in str(e)


def test_dedup_drops_identical_layouts():
    g = {"net_x": np.ones((3, 2), np.float32), "y": np.zeros((3, 4))}
    idx = [{"run": "a", "design": "mac8", "settings": {"x": 1}}, {"run": "b", "design": "mac8", "settings": {"x": 2}}]
    s = protocol.splits(idx, {"a": g, "b": g})
    assert s["b"][0] == "dup"


def test_scramble_preserves_degrees_and_rewires():
    rng = np.random.default_rng(0)
    B = sp.csr_matrix((rng.random((200, 80)) < 0.1) * rng.random((200, 80)))
    S = scramble(B, 1)
    assert np.allclose(np.asarray(B.sum(1)).ravel().round(9), np.asarray(S.sum(1)).ravel().round(9))  # net weight
    assert (B > 0).sum() >= (S > 0).sum()  # merged duplicates only
    co_b, co_s = (B > 0).astype(int) @ (B > 0).T.astype(int), (S > 0).astype(int) @ (S > 0).T.astype(int)
    assert (co_b != co_s).nnz > 0  # who shares a tile changed (a relabelling would keep it)


def test_sym_normalisation():
    B = sp.csr_matrix(np.array([[1.0, 1.0, 0.0], [0.0, 1.0, 1.0]]))
    S = sym(B).toarray()
    assert np.isclose(S[0, 1], 1 / np.sqrt(2 * 2))


def test_hole_control_on_toy_lattice():
    nx = ny = 12
    ids = np.arange(nx * ny).reshape(nx, ny)
    a = np.concatenate([ids[:-1, :].ravel(), ids[:, :-1].ravel()])
    b = np.concatenate([ids[1:, :].ravel(), ids[:, 1:].ravel()])
    A2 = sp.csr_matrix((np.ones(2 * len(a)), (np.concatenate([a, b]), np.concatenate([b, a]))), shape=(144, 144))
    # one net per tile, sitting on that tile
    g = {"B12": sp.eye(144, format="csr"), "A2": A2, "grid": (nx, ny), "hpwl": np.arange(144.0),
         "degree": np.full(144, 2.0), "tile_x": np.zeros((144, 12))}
    c = control_targets(g)
    hole = c["hole"].reshape(nx, ny)
    assert hole.sum() > 0 and hole[:, ny // 2].sum() > 0  # the hole covers the reference row
    c2 = c["c2"].reshape(nx, ny)
    cols = np.where(hole.any(1))[0]
    assert c2[: cols.min(), ny // 2].min() > 0  # directly behind the hole: a detour
    assert np.allclose(c2[cols.max() + 1:, :], 0)  # between the hole and the reference: none
