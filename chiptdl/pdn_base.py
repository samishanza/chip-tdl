"""Track P2 physics base (Amendment 3): `strap_base`.

Each met1 node's injected current is lumped onto the nearest via-stack landing on the same met1 rail: nearest by rail
resistance (multi-source Dijkstra over met1 edges weighted 1/g); ties go to the lower node index. The reduced network
(every node off met1, plus the landings, and the edges among them) is solved exactly. A met1 node takes its landing's
drop. What the base misses is mostly the rail drop between straps, which the models learn as a residual.

    .venv/bin/python -m chiptdl.pdn_base          # data/pdn_base/<run>_k<k>.npz for every complex; data/pdn_base_index.json
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.sparse.csgraph import dijkstra

ROOT = Path(__file__).resolve().parents[1]
CX = ROOT / "data/pdn_cx"
OUT = ROOT / "data/pdn_base"


def edge_kind(ex):
    """Edge kind (0-4 wire on met1..met5, 5-8 via) from the one-hot block stored in the complex features."""
    return np.asarray(ex[:, :9]).argmax(1)


def strap_base(nodes, edges, g, inj, src, kind):
    """Returns (base drop per node in volts, landing index per node, stats)."""
    V = len(nodes)
    layer = nodes[:, 0].astype(int)
    m1 = layer == 0
    land = np.zeros(V, bool)
    via1 = kind == 5
    land[edges[via1].ravel()] = True
    land &= m1
    # nearest landing along met1
    e1 = m1[edges[:, 0]] & m1[edges[:, 1]]
    a, b = edges[e1, 0], edges[e1, 1]
    W = sp.csr_matrix((np.concatenate([1 / g[e1], 1 / g[e1]]), (np.concatenate([a, b]), np.concatenate([b, a]))), shape=(V, V))
    L = np.flatnonzero(land)
    owner = np.arange(V)
    orphan = 0
    if len(L):
        dist, _, srcs = dijkstra(W, directed=False, indices=L, min_only=True, return_predecessors=True)
        reach = np.isfinite(dist) & m1
        owner[reach] = srcs[reach]
        miss = m1 & ~reach & ~land
        if miss.any():  # met1 nodes on a rail piece with no landing: nearest landing by position (reported)
            orphan = int(miss.sum())
            from scipy.spatial import cKDTree
            owner[miss] = L[cKDTree(nodes[L, 1:]).query(nodes[miss, 1:])[1]]
    keep = ~m1 | land
    # reduced network
    ek = keep[edges[:, 0]] & keep[edges[:, 1]]
    idx = -np.ones(V, np.int64)
    idx[keep] = np.arange(keep.sum())
    re = idx[edges[ek]]
    Vr = int(keep.sum())
    inj_r = np.bincount(idx[owner], inj, Vr)  # every node's current lands on its owner (itself if kept)
    src_r = src[keep]
    B = sp.csr_matrix((np.concatenate([np.ones(len(re)), -np.ones(len(re))]),
                       (np.concatenate([re[:, 0], re[:, 1]]), np.tile(np.arange(len(re)), 2))), shape=(Vr, len(re)))
    G = (B @ sp.diags(g[ek]) @ B.T).tocsc()
    f = ~src_r
    t = time.perf_counter()
    dr = np.zeros(Vr)
    dr[f] = spla.spsolve(G[f][:, f], inj_r[f])
    solve_s = time.perf_counter() - t
    base = dr[idx[owner]]
    return base, owner, {"V_reduced": Vr, "landings": int(land.sum()), "orphan_met1": orphan, "solve_s": solve_s}


def one(path):
    z = np.load(path)
    t = time.perf_counter()
    base, owner, st = strap_base(z["nodes"], z["edges"], z["g"], z["inj"], z["src"], edge_kind(z["ex"]))
    st["total_s"] = time.perf_counter() - t
    d = z["drop"]
    st.update({"key": path.stem, "worst_uV": 1e6 * float(d.max()), "base_worst_uV": 1e6 * float(base.max()),
               "base_nmae_pct": float(np.mean(np.abs(base - d)) / d.max() * 100)})
    np.savez_compressed(OUT / f"{path.stem}.npz", base=base.astype(np.float64), owner=owner)
    return st


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for f in sorted(CX.glob("*_k*.npz")):
        rows.append(one(f))
    (ROOT / "data/pdn_base_index.json").write_text(json.dumps(rows, indent=1))
    print(len(rows), "bases; orphans", sum(r["orphan_met1"] for r in rows))


if __name__ == "__main__":
    main()
