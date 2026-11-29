"""Track P complex on a solved PDN: faces (2-cells), B2, Betti numbers, synthetic cutouts, and model features.

Faces (pre-registered in Amendment 2):
  - The grid is traced as a planar graph in projection. Columns are (x, y) points; vias and zero-length connectors
    are vertical. The faces are the bounded faces of that embedding, found by half-edge tracing.
  - Each face boundary is a closed walk in projection, lifted to 3D by inserting the via chain inside each column
    where consecutive boundary pieces sit on different layers. Any closed walk lifts to a cycle, so B1 @ B2 = 0
    holds exactly (checked by `check`).
  - A face is NOT filled when its centroid lies inside a hard-macro footprint and one of its boundary layers is
    obstructed by that macro (LEF OBS). Synthetic cutouts obstruct met1-met3, as cim16x4's CIM macro does.
b1 of the filled complex = (E - V + b0) - (#filled faces). This holds when the faces are independent, as the bounded
faces of a connected planar embedding are. `planar_gap` = (E - V + b0) - (#bounded faces) must be 0; it is reported.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.csgraph as csg

from chiptdl import pdn

LOWER = ("met1", "met2", "met3")


@dataclass
class Complex:
    p: pdn.PDN
    faces: list = field(default_factory=list)  # list of (edge ids, signs)
    face_cent: np.ndarray | None = None  # (F, 2)
    face_area: np.ndarray | None = None
    face_bbox: np.ndarray | None = None  # (F, 4) x1, y1, x2, y2 of the boundary in projection
    face_layers: np.ndarray | None = None  # (F, 5) boundary layer one-hot
    filled: np.ndarray | None = None  # (F,) bool
    planar_gap: int = 0
    lift_failed: int = 0
    b0: int = 1
    b1_skel: int = 0
    b1: int = 0


def _vertical(p: pdn.PDN, snap=1e-3):
    xy = np.round(p.nodes[:, 1:] / snap).astype(np.int64)
    cu, cv = xy[p.edges[:, 0]], xy[p.edges[:, 1]]
    return np.all(cu == cv, axis=1), xy


def faces(p: pdn.PDN, macros_rects=(), snap=1e-3) -> Complex:
    """macros_rects: [(x1, y1, x2, y2, obs_layer_set)]."""
    vert, xy = _vertical(p, snap)
    col_of = {}
    col = np.empty(len(p.nodes), np.int64)
    for i, k in enumerate(map(tuple, xy)):
        col[i] = col_of.setdefault(k, len(col_of))
    cxy = np.zeros((len(col_of), 2))
    for k, c in col_of.items():
        cxy[c] = np.array(k) * snap
    # vertical graph inside columns, for lifting
    ve = np.where(vert)[0]
    vadj: dict[int, list] = {}
    for e in ve:
        a, b = p.edges[e]
        vadj.setdefault(a, []).append((b, e))
        vadj.setdefault(b, []).append((a, e))

    def vpath(a, b):
        if a == b:
            return []
        prev, frontier = {a: None}, [a]
        while frontier:
            nxt = []
            for u in frontier:
                for w, e in vadj.get(u, []):
                    if w not in prev:
                        prev[w] = (u, e)
                        if w == b:
                            out, x = [], b
                            while prev[x] is not None:
                                u_, e_ = prev[x]
                                out.append((e_, u_, x))
                                x = u_
                            return out[::-1]
                        nxt.append(w)
            frontier = nxt
        return None

    he = np.where(~vert)[0]  # horizontal-in-projection edges
    # half-edges: 2*k = edge he[k] from tail to head, 2*k+1 reversed
    tails = np.concatenate([p.edges[he, 0], p.edges[he, 1]])
    heads = np.concatenate([p.edges[he, 1], p.edges[he, 0]])
    H = len(tails)
    hid = np.concatenate([np.arange(len(he)) * 2, np.arange(len(he)) * 2 + 1])
    T = np.empty(H, np.int64)
    Hd = np.empty(H, np.int64)
    T[hid], Hd[hid] = tails, heads
    ct, ch = col[T], col[Hd]
    ang = np.arctan2(cxy[ch, 1] - cxy[ct, 1], cxy[ch, 0] - cxy[ct, 0])
    # outgoing half-edges per column sorted counter-clockwise
    srt = np.lexsort((np.arange(H), ang, ct))
    pos = np.empty(H, np.int64)
    pos[srt] = np.arange(H)
    start = np.searchsorted(ct[srt], np.arange(len(col_of)))
    end = np.searchsorted(ct[srt], np.arange(len(col_of)), side="right")
    twin = np.arange(H) ^ 1

    def nxt(h):
        t = twin[h]  # outgoing from the head column
        c = ct[t]
        i = pos[t] - 1
        if i < start[c]:
            i = end[c] - 1
        return srt[i]  # clockwise neighbour of the twin -> face on the left

    seen = np.zeros(H, bool)
    cx = Complex(p)
    cents, areas, lays, fill, boxes = [], [], [], [], []
    n_bounded = 0
    for h0 in range(H):
        if seen[h0]:
            continue
        cyc, h = [], h0
        while not seen[h]:
            seen[h] = True
            cyc.append(h)
            h = nxt(h)
        pts = cxy[ct[cyc]]
        a = 0.5 * float(np.sum(pts[:, 0] * np.roll(pts[:, 1], -1) - np.roll(pts[:, 0], -1) * pts[:, 1]))
        if a <= 1e-9:
            continue  # outer face(s) and degenerate tree walks
        n_bounded += 1
        coef: dict[int, int] = {}
        ok = True
        for i, hh in enumerate(cyc):
            e = he[hh >> 1]
            s = 1 if (hh & 1) == 0 else -1
            coef[e] = coef.get(e, 0) + s
            # vertical connection from this half-edge's head node to the next half-edge's tail node
            nh = cyc[(i + 1) % len(cyc)]
            vp = vpath(Hd[hh], T[nh])
            if vp is None:
                ok = False
                break
            for ev, u, w in vp:
                sv = 1 if p.edges[ev, 0] == u else -1
                coef[ev] = coef.get(ev, 0) + sv
        if not ok:
            cx.lift_failed += 1
            continue
        coef = {e: c for e, c in coef.items() if c != 0}
        es = np.fromiter(coef.keys(), np.int64)
        layer_hot = np.zeros(5)
        for e in es:
            k = p.kind[e]
            if k < 5:
                layer_hot[k] = 1
        c_ = pts.mean(0)
        f = True
        for x1, y1, x2, y2, obs in macros_rects:
            if x1 < c_[0] < x2 and y1 < c_[1] < y2 and any(layer_hot[pdn.LAYERS.index(l)] for l in obs if l in pdn.LAYERS):
                f = False
        cx.faces.append((es, np.fromiter(coef.values(), np.int64)))
        cents.append(c_), areas.append(a), lays.append(layer_hot), fill.append(f)
        boxes.append((*pts.min(0), *pts.max(0)))
    cx.face_cent = np.array(cents).reshape(-1, 2)
    cx.face_area = np.array(areas)
    cx.face_bbox = np.array(boxes, float).reshape(-1, 4)
    cx.face_layers = np.array(lays).reshape(-1, 5)
    cx.filled = np.array(fill, bool)
    b0, _ = pdn.components(p)
    cx.b0 = int(b0)
    cx.b1_skel = len(p.edges) - len(p.nodes) + cx.b0
    cx.planar_gap = cx.b1_skel - n_bounded
    cx.b1 = cx.b1_skel - int(cx.filled.sum())
    return cx


def B2(cx: Complex, filled_only=True) -> sp.csr_matrix:
    r, c, v = [], [], []
    j = 0
    for k, (es, cs) in enumerate(cx.faces):
        if filled_only and not cx.filled[k]:
            continue
        r.append(es), c.append(np.full(len(es), j)), v.append(cs)
        j += 1
    if not r:
        return sp.csr_matrix((len(cx.p.edges), 0))
    return sp.csr_matrix((np.concatenate(v).astype(float), (np.concatenate(r), np.concatenate(c))),
                         shape=(len(cx.p.edges), j))


def check(cx: Complex) -> float:
    """max |B1 B2| (must be 0)."""
    m = pdn.incidence(cx.p) @ B2(cx, filled_only=False)
    return float(abs(m).max()) if m.nnz else 0.0


# ---------------------------------------------------------------- synthetic cutouts (P-H2)

def cutout(p: pdn.PDN, rects, layers=LOWER):
    """Delete every node on `layers` strictly inside any rect (and its branches and current); drop components left
    without a source (their current is reported). Returns (new PDN, removed current A). Labels must be re-solved."""
    li = [pdn.LAYERS.index(l) for l in layers]
    kill = np.zeros(len(p.nodes), bool)
    for x1, y1, x2, y2 in rects:
        kill |= np.isin(p.nodes[:, 0], li) & (p.nodes[:, 1] > x1) & (p.nodes[:, 1] < x2) & (p.nodes[:, 2] > y1) & (p.nodes[:, 2] < y2)
    keep_e = ~(kill[p.edges[:, 0]] | kill[p.edges[:, 1]])
    removed = float(p.inj[kill].sum())
    q = _subset(p, ~kill, keep_e)
    n, lab = pdn.components(q)
    ok = np.zeros(n, bool)
    ok[np.unique(lab[q.src])] = True
    alive = ok[lab]
    removed += float(q.inj[~alive].sum())
    q = _subset(q, alive, alive[q.edges[:, 0]] & alive[q.edges[:, 1]])
    return q, removed


def _subset(p, keep_n, keep_e):
    remap = -np.ones(len(p.nodes), np.int64)
    remap[keep_n] = np.arange(keep_n.sum())
    e = remap[p.edges[keep_e]]
    return pdn.PDN(p.net, p.nodes[keep_n], e, p.g[keep_e], p.kind[keep_e], p.length[keep_e], p.width[keep_e],
                   p.inj[keep_n], p.src[keep_n])


def random_rects(p: pdn.PDN, k: int, seed: int, frac=0.25):
    """k non-overlapping squares of side frac * min(die extent), inside the grid's bounding box."""
    rng = np.random.default_rng(seed)
    x0, y0 = p.nodes[:, 1].min(), p.nodes[:, 2].min()
    x1, y1 = p.nodes[:, 1].max(), p.nodes[:, 2].max()
    s = frac * min(x1 - x0, y1 - y0)
    out, tries = [], 0
    while len(out) < k and tries < 1000:
        tries += 1
        ax, ay = rng.uniform(x0 + 0.05 * s, x1 - 1.05 * s), rng.uniform(y0 + 0.05 * s, y1 - 1.05 * s)
        r = (ax, ay, ax + s, ay + s)
        if all(r[2] < o[0] or o[2] < r[0] or r[3] < o[1] or o[3] < r[1] for o in out):
            out.append(r)
    return out


# ---------------------------------------------------------------- features

def sp_resistance(p: pdn.PDN):
    """Shortest-path resistance (ohm) from each node to the nearest source: Dijkstra on 1/g. Not the solve."""
    V = len(p.nodes)
    w = 1.0 / p.g
    A = sp.csr_matrix((np.concatenate([w, w]), (np.concatenate([p.edges[:, 0], p.edges[:, 1]]),
                                                 np.concatenate([p.edges[:, 1], p.edges[:, 0]]))), shape=(V + 1, V + 1))
    A = A.tolil()
    for s in np.where(p.src)[0]:
        A[V, s] = 1e-12
        A[s, V] = 1e-12
    d = csg.dijkstra(A.tocsr(), directed=False, indices=V)
    return d[:V]


def rwse(p: pdn.PDN, k=8, probes=32, seed=0):
    """diag(P^j), j = 1..k, P the conductance-weighted random walk; exact below 1500 nodes, Hutchinson above."""
    V = len(p.nodes)
    W = sp.csr_matrix((np.concatenate([p.g, p.g]), (np.concatenate([p.edges[:, 0], p.edges[:, 1]]),
                                                     np.concatenate([p.edges[:, 1], p.edges[:, 0]]))), shape=(V, V))
    deg = np.asarray(W.sum(1)).ravel()
    P = sp.diags(1 / np.maximum(deg, 1e-30)) @ W
    out = np.zeros((V, k))
    if V <= 1500:
        M = np.eye(V)
        Pd = P.toarray()
        for j in range(k):
            M = M @ Pd
            out[:, j] = np.diag(M)
        return out
    rng = np.random.default_rng(seed)
    Z = rng.choice([-1.0, 1.0], size=(V, probes))
    Y = Z.copy()
    for j in range(k):
        Y = P @ Y
        out[:, j] = (Z * Y).mean(1)
    return out


def features(cx: Complex, pe=False):
    """node_x, edge_x, face_x (numpy). Currents enter normalised by the design's total current."""
    p = cx.p
    V, E = len(p.nodes), len(p.edges)
    lo, hi = p.nodes[:, 1:].min(0), p.nodes[:, 1:].max(0)
    span = np.maximum(hi - lo, 1e-9)
    itot = max(p.inj.sum(), 1e-30)
    deg = np.bincount(p.edges.ravel(), minlength=V)
    gsum = np.bincount(p.edges[:, 0], p.g, V) + np.bincount(p.edges[:, 1], p.g, V)
    lay = np.eye(5)[p.nodes[:, 0].astype(int)]
    # local current density: injected current in a 10 um neighbourhood (by tile), normalised
    tile = np.floor((p.nodes[:, 1:] - lo) / 10.0).astype(np.int64)
    tid = tile[:, 0] * 100003 + tile[:, 1]
    u, inv = np.unique(tid, return_inverse=True)
    dens = np.bincount(inv, p.inj, len(u))[inv] / itot
    nx = np.column_stack([lay, (p.nodes[:, 1:] - lo) / span, p.inj / itot * np.sqrt(V), p.src.astype(float),
                          np.log1p(deg), np.log(gsum + 1e-9), dens * np.sqrt(len(u))])
    face_count = np.zeros(V)
    for k, (es, _) in enumerate(cx.faces):
        if cx.filled[k]:
            ns = np.unique(p.edges[es].ravel())
            face_count[ns] += 1
    if pe:
        spr = sp_resistance(p)
        nx = np.column_stack([nx, rwse(p), np.log1p(spr * 1e3), face_count,
                              np.full(V, math.log1p(max(cx.b1, 0)))])
    kind = np.eye(9)[p.kind]
    ex = np.column_stack([kind, np.log(p.g), np.log1p(p.length), np.log1p(p.width)])
    F = int(cx.filled.sum())
    if F:
        fx = np.column_stack([np.log1p(cx.face_area[cx.filled]), cx.face_layers[cx.filled],
                              np.log1p([len(cx.faces[k][0]) for k in np.where(cx.filled)[0]])])
    else:
        fx = np.zeros((0, 7))
    return nx.astype(np.float32), ex.astype(np.float32), fx.astype(np.float32)
