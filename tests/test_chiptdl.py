"""What can be quietly wrong: parser totals, complex incidences, the physics estimate, model equivariance."""
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
RUN = Path.home() / "die-studio/runs/github/45929574438"  # mac8, Die Studio's first signed-off run
DEF = next(RUN.glob("*/orfs/results/*/*/base/6_final.def"), None) if RUN.exists() else None
LEF = ROOT / "external/die-studio/backend/pdk/sky130hd/sky130_fd_sc_hd_merged.lef.gz"
need_data = pytest.mark.skipif(DEF is None or not LEF.exists(), reason="Die Studio run or clone not present")


@need_data
def test_parsers_match_die_studio():
    sys.path.insert(0, str(ROOT / "external/die-studio"))
    from backend.engines import spef as dspef
    from backend.parsers.defparse import parse_def

    from chiptdl.layout import read_def, read_spef

    L, P = read_def(DEF), read_spef(DEF.with_suffix(".spef"))
    D, S = parse_def(DEF), dspef.load(DEF.with_suffix(".spef"))
    assert L.net_names == list(D.nets) and len(L.comp_names) == len(D.components)
    for i, n in enumerate(L.net_names):
        wl = sum(abs(s.x2 - s.x1) + abs(s.y2 - s.y1) for s in D.nets[n].segments)
        assert abs(wl - L.net_wl[i]) < 1e-9 and L.net_vias[i] == len(D.nets[n].vias)
        assert len(L.net_pins[i]) == len(D.nets[n].pins)
    for n, c in P.total_c.items():
        assert abs(S.nets[n].total_cap * 1000 - c) < 1e-9
        assert abs(sum(e[2] for e in S.nets[n].edges) - P.res[n]) < 1e-9


@need_data
def test_complex_invariants():
    from chiptdl.complex import build
    from chiptdl.layout import read_def, read_lef, read_spef

    g = build(read_def(DEF), read_spef(DEF.with_suffix(".spef")), read_lef(LEF))
    B01, B12 = g["B01"], g["B12"]
    assert set(np.unique(B01.data)) == {1.0}
    assert np.all(np.asarray(B01.sum(0)).ravel() >= 1)  # every net touches a cell (or only I/O pins + a cell)
    assert np.allclose(np.asarray(B12.sum(1)).ravel(), 1.0)  # RUDY shares of a net sum to one
    assert np.all(g["rmst"] >= g["hpwl"] - 1e-9)  # any spanning tree is at least the half-perimeter
    assert (g["A2"] != g["A2"].T).nnz == 0
    nx, ny = g["grid"]
    assert g["A2"].nnz == 2 * (2 * nx * ny - nx - ny)


def test_rmst_small_cases():
    from chiptdl.complex import rmst

    assert rmst(np.array([[0, 0], [3, 4]])) == 7
    assert rmst(np.array([[0, 0], [2, 0], [2, 2], [0, 2]])) == 6  # square: three sides


@pytest.mark.parametrize("kind", ["ccnn", "hgnn", "tilenet", "mlp"])
def test_net_permutation_equivariance(kind):
    import scipy.sparse as sp

    from chiptdl.models import build
    from chiptdl.train import _sp

    rng = np.random.default_rng(0)
    C, N, T = 9, 7, 5
    B01 = sp.csr_matrix((rng.random((C, N)) < 0.4).astype(float) + np.eye(C, N))
    B12 = sp.csr_matrix(rng.random((N, T)) * (rng.random((N, T)) < 0.5) + np.eye(N, T))
    A2 = sp.csr_matrix(np.eye(T, k=1) + np.eye(T, k=-1))

    def g(perm):
        b01, b12 = B01[:, perm], B12[perm]
        return {"cell_x": torch.tensor(cx), "net_x": torch.tensor(nxf[perm]), "tile_x": torch.tensor(tx),
                "C2N": _sp(b01, rownorm=True, transpose=True), "N2C": _sp(b01, rownorm=True),
                "T2N": _sp(b12, rownorm=True), "N2T": _sp(b12, transpose=True), "T2T": _sp(A2, rownorm=True)}

    cx, nxf, tx = (rng.normal(size=s).astype(np.float32) for s in ((C, 8), (N, 14), (T, 7)))
    torch.manual_seed(0)
    m = build(kind, 8, 14, 7).eval()
    perm = rng.permutation(N)
    with torch.no_grad():
        a, b = m(g(np.arange(N))), m(g(perm))
    assert torch.allclose(a[perm], b, atol=1e-5)
