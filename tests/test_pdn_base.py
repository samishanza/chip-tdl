import numpy as np

from chiptdl.pdn_base import strap_base


def chain():
    # met1 rail 0-1-2-3 (1 ohm each); node 4 on met2 above node 0 (via, 1 ohm) is the source.
    nodes = np.array([[0, 0, 0], [0, 1, 0], [0, 2, 0], [0, 3, 0], [1, 0, 0]], float)
    edges = np.array([[0, 1], [1, 2], [2, 3], [0, 4]])
    g = np.ones(4)
    kind = np.array([0, 0, 0, 5])
    inj = np.array([0, 1.0, 1.0, 1.0, 0])
    src = np.array([False, False, False, False, True])
    return nodes, edges, g, inj, src, kind


def test_lumping_to_the_only_landing():
    base, owner, st = strap_base(*chain())
    assert list(owner[:4]) == [0, 0, 0, 0] and st["landings"] == 1
    # all 3 A flow through the 1-ohm via: landing drop 3 V, and every rail node takes it
    assert np.allclose(base[:4], 3.0) and base[4] == 0


def test_every_met1_node_a_landing_is_exact():
    nodes, edges, g, inj, src, kind = chain()
    # give each rail node its own via to a source above it: then the reduced network is the full network
    nodes = np.vstack([nodes, [[1, 1, 0], [1, 2, 0], [1, 3, 0]]])
    edges = np.vstack([edges, [[1, 5], [2, 6], [3, 7]]])
    g, kind = np.ones(7), np.array([0, 0, 0, 5, 5, 5, 5])
    inj = np.concatenate([inj, np.zeros(3)])
    src = np.concatenate([src, [True, True, True]])
    base, _, _ = strap_base(nodes, edges, g, inj, src, kind)
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla
    V = len(nodes)
    B = sp.csr_matrix((np.r_[np.ones(7), -np.ones(7)], (np.r_[edges[:, 0], edges[:, 1]], np.r_[np.arange(7), np.arange(7)])), shape=(V, 7))
    G = (B @ sp.diags(g) @ B.T).tocsc()
    f = ~src
    d = np.zeros(V)
    d[f] = spla.spsolve(G[f][:, f], inj[f])
    # rail edges among landings are kept, so the reduced solve is exact
    assert np.allclose(base, d)
