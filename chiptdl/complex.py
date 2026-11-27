"""A placed layout as a combinatorial complex, with features computed from the placement only.

Ranks
  0  cells      standard cells and macros that touch a signal net (fill, tap and decap cells have none)
  1  nets       hyperedges: a net is incident to every cell it has a pin on (B01, cells x nets)
  2  tiles      a uniform grid of layout tiles (TILE um); a net is incident to every tile its bounding box covers,
                weighted by its RUDY share (B12, nets x tiles). Tiles are adjacent to their four neighbours (A2).

Unlike a simplicial or cell complex, a net's boundary is not a set of rank-0 cells of a fixed size, and tiles are not
built from nets: this is the combinatorial-complex setting of Hajij et al. (2023) and TopoModelX.

Labels (rank 1) come from the routed DEF and the SPEF: routed wire length, total capacitance, coupling capacitance and
total resistance. Features come from cell positions and pins only, as they are known before routing.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import minimum_spanning_tree

from chiptdl.layout import Layout, Macro, Parasitics, place_pin

TILE = 10.0  # um; SKY130 routing GCells in OpenROAD are about 15 met1 tracks (~7 um)
CELL_F = ("log_width", "log_pins", "sequential", "buffer", "macro", "drive", "tile_util", "tile_pins")
NET_F = ("log_degree", "log_hpwl", "log_rmst", "log_w", "log_h", "aspect", "io", "clock", "rudy_mean",
         "rudy_max", "util_mean", "pins_in_box", "driver_drive", "log_rmst_over_hpwl")
TILE_F = ("util", "pin_density", "rudy", "rudy_h", "rudy_v", "edge_dist", "macro_frac",
          "x_mm", "y_mm", "x_frac", "y_frac", "log_nets")  # round 3: absolute coordinates (cover-breaking), net count
LABELS = ("wl_um", "c_total_ff", "c_coupling_ff", "r_ohm")


def rmst(xy: np.ndarray) -> float:
    """Rectilinear minimum spanning tree length (um). An upper bound on the Steiner tree within a factor 1.5."""
    n = len(xy)
    if n < 2:
        return 0.0
    if n == 2:
        return float(np.abs(xy[0] - xy[1]).sum())
    if n > 3000:  # rare (unbuffered high-fanout); sqrt-area estimate of a Steiner tree
        w, h = np.ptp(xy, axis=0)
        return float(0.7 * np.sqrt(n * max(w * h, 1.0)) + w + h)
    d = np.abs(xy[:, None, :] - xy[None, :, :]).sum(-1)
    d[d == 0] = 1e-9  # coincident pins are still connected
    return float(minimum_spanning_tree(np.triu(d)).sum())


def _drive(macro: str) -> float:
    tail = macro.rsplit("_", 1)[-1]
    return float(tail) if tail.isdigit() else 1.0


def build(L: Layout, P: Parasitics, macros: dict[str, Macro]) -> dict:
    x0, y0, x1, y1 = L.die
    nx, ny = max(int(np.ceil((x1 - x0) / TILE)), 1), max(int(np.ceil((y1 - y0) / TILE)), 1)
    T = nx * ny

    def tile_of(x, y):
        return (np.clip(((x - x0) // TILE).astype(int), 0, nx - 1) * ny
                + np.clip(((y - y0) // TILE).astype(int), 0, ny - 1))

    # nets kept: signal/clock nets with >= 2 placed pins and a SPEF entry
    keep, pin_xy, pin_comp, drv_macro = [], [], [], []
    for i, (name, pins, use) in enumerate(zip(L.net_names, L.net_pins, L.net_use)):
        if use not in ("SIGNAL", "CLOCK") or name not in P.total_c or len(pins) < 2:
            continue
        xy, comps = [], []
        for c, pin in pins:
            if c < 0:
                p = L.io_xy[-1 - c]
                if np.isnan(p).any():
                    continue
                xy.append(p), comps.append(c)
                continue
            mac = macros.get(L.comp_macro[c])
            cx, cy = L.comp_xy[c]
            if mac is None:
                xy.append((cx, cy))
            else:
                px, py = mac.pins.get(pin, (mac.w / 2, mac.h / 2))
                xy.append(place_pin(cx, cy, L.comp_orient[c], mac, px, py))
            comps.append(c)
        if len(xy) < 2:
            continue
        keep.append(i), pin_xy.append(np.array(xy, float)), pin_comp.append(comps)
        drv = [L.comp_macro[c] for c in comps if c >= 0]
        drv_macro.append(drv[-1] if drv else "")  # OpenROAD writes the driver last in our runs; drive is a weak feature
    N = len(keep)

    # cells: components with at least one kept pin
    used = sorted({c for comps in pin_comp for c in comps if c >= 0})
    cidx = {c: k for k, c in enumerate(used)}
    C = len(used)
    rows, cols = [], []
    for j, comps in enumerate(pin_comp):
        for c in set(comps):
            if c >= 0:
                rows.append(cidx[c]), cols.append(j)
    B01 = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(C, N))

    # tile occupancy from every placed component (including fill/tap: they occupy area but carry no nets)
    util = np.zeros(T)
    macro_area = np.zeros(T)
    for c, (mname, (cx, cy)) in enumerate(zip(L.comp_macro, L.comp_xy)):
        m = macros.get(mname)
        if m is None or m.cls.startswith("CORE SPACER") or "fill" in mname or "tap" in mname or "decap" in mname:
            continue
        # spread area over covered tiles (macros can be far larger than a tile)
        xa, xb = cx, cx + (m.h if L.comp_orient[c] in ("E", "W", "FE", "FW") else m.w)
        ya, yb = cy, cy + (m.w if L.comp_orient[c] in ("E", "W", "FE", "FW") else m.h)
        ia, ib = int((xa - x0) // TILE), int(min((xb - x0) // TILE, nx - 1))
        ja, jb = int((ya - y0) // TILE), int(min((yb - y0) // TILE, ny - 1))
        for ii in range(max(ia, 0), ib + 1):
            ox = min(xb, x0 + (ii + 1) * TILE) - max(xa, x0 + ii * TILE)
            for jj in range(max(ja, 0), jb + 1):
                oy = min(yb, y0 + (jj + 1) * TILE) - max(ya, y0 + jj * TILE)
                if ox > 0 and oy > 0:
                    util[ii * ny + jj] += ox * oy
                    if m.cls.startswith("BLOCK"):
                        macro_area[ii * ny + jj] += ox * oy
    util /= TILE * TILE
    macro_frac = macro_area / (TILE * TILE)
    all_xy = np.concatenate(pin_xy) if N else np.zeros((0, 2))
    pin_den = np.bincount(tile_of(all_xy[:, 0], all_xy[:, 1]), minlength=T) / (TILE * TILE)

    # RUDY: a net spreads wire density (w + h) / (w h) uniformly over its bounding box
    nb_r, nb_c, nb_w = [], [], []
    rudy, rudy_h, rudy_v = np.zeros(T), np.zeros(T), np.zeros(T)
    hpwl, rm, bw, bh = np.zeros(N), np.zeros(N), np.zeros(N), np.zeros(N)
    for j, xy in enumerate(pin_xy):
        lo, hi = xy.min(0), xy.max(0)
        w, h = max(hi[0] - lo[0], 0.5), max(hi[1] - lo[1], 0.5)
        bw[j], bh[j] = hi[0] - lo[0], hi[1] - lo[1]
        hpwl[j] = bw[j] + bh[j]
        rm[j] = rmst(xy)
        ia, ib = int((lo[0] - x0) // TILE), int((hi[0] - x0) // TILE)
        ja, jb = int((lo[1] - y0) // TILE), int((hi[1] - y0) // TILE)
        ii, jj = np.meshgrid(np.arange(max(ia, 0), min(ib, nx - 1) + 1), np.arange(max(ja, 0), min(jb, ny - 1) + 1),
                             indexing="ij")
        ii, jj = ii.ravel(), jj.ravel()
        ox = np.minimum(lo[0] + w, x0 + (ii + 1) * TILE) - np.maximum(lo[0], x0 + ii * TILE)
        oy = np.minimum(lo[1] + h, y0 + (jj + 1) * TILE) - np.maximum(lo[1], y0 + jj * TILE)
        ov = np.clip(ox, 0, None) * np.clip(oy, 0, None)
        share = ov / max(ov.sum(), 1e-12)  # fraction of the net's box in each tile
        t = ii * ny + jj
        nb_r.append(np.full(len(t), j)), nb_c.append(t), nb_w.append(share)
        dens = rm[j] * share / (TILE * TILE)  # um of wire per um^2, using the RMST as the wire length
        rudy[t] += dens
        rudy_h[t] += dens * bw[j] / max(hpwl[j], 1e-9)
        rudy_v[t] += dens * bh[j] / max(hpwl[j], 1e-9)
    r_, c_, w_ = (np.concatenate(a) if N else np.zeros(0) for a in (nb_r, nb_c, nb_w))
    B12 = sp.csr_matrix((w_, (r_.astype(int), c_.astype(int))), shape=(N, T))

    # tile adjacency (4-neighbour lattice)
    ids = np.arange(T).reshape(nx, ny)
    a = np.concatenate([ids[:-1, :].ravel(), ids[:, :-1].ravel()])
    b = np.concatenate([ids[1:, :].ravel(), ids[:, 1:].ravel()])
    A2 = sp.csr_matrix((np.ones(2 * len(a)), (np.concatenate([a, b]), np.concatenate([b, a]))), shape=(T, T))

    ti, tj = np.divmod(np.arange(T), ny)
    edge = np.minimum.reduce([ti, nx - 1 - ti, tj, ny - 1 - tj]) / max(min(nx, ny) / 2, 1)
    cx_t, cy_t = x0 + (ti + 0.5) * TILE, y0 + (tj + 0.5) * TILE
    tile_nets = np.bincount(c_.astype(int), minlength=T) if N else np.zeros(T)
    tile_x = np.stack([util, pin_den, rudy, rudy_h, rudy_v, edge, macro_frac, cx_t / 1000, cy_t / 1000,
                       (ti + 0.5) / nx, (tj + 0.5) / ny, np.log1p(tile_nets)], 1)

    # cell features
    cm = [L.comp_macro[c] for c in used]
    cxy = L.comp_xy[used] if C else np.zeros((0, 2))
    mw = np.array([macros[m].w if m in macros else 1.0 for m in cm])
    npin = np.asarray(B01.sum(1)).ravel()
    ct = tile_of(cxy[:, 0], cxy[:, 1]) if C else np.zeros(0, int)
    cell_x = np.stack([np.log1p(mw), np.log1p(npin),
                       [float(any(k in m for k in ("df", "dl", "edf", "sdf"))) for m in cm],
                       [float(any(k in m for k in ("buf", "clkbuf", "inv"))) for m in cm],
                       [float(macros[m].cls.startswith("BLOCK")) if m in macros else 0.0 for m in cm],
                       [np.log1p(_drive(m)) for m in cm], util[ct], pin_den[ct]], 1) if C else np.zeros((0, len(CELL_F)))

    # net features
    deg = np.array([len(x) for x in pin_xy], float)
    B12c = B12.tocsr()
    rudy_mean = B12c @ rudy
    rudy_max = np.array([rudy[B12c.indices[B12c.indptr[j]:B12c.indptr[j + 1]]].max() for j in range(N)]) if N else np.zeros(0)
    util_mean = B12c @ util
    pins_box = B12c @ (pin_den * TILE * TILE)
    is_io = np.array([float(any(c < 0 for c in comps)) for comps in pin_comp])
    is_clk = np.array([float(L.net_use[i] == "CLOCK" or "clk" in L.net_names[i].lower()) for i in keep])
    net_x = np.stack([np.log(deg), np.log1p(hpwl), np.log1p(rm), np.log1p(bw), np.log1p(bh),
                      (bw - bh) / np.maximum(hpwl, 1e-9), is_io, is_clk, rudy_mean, rudy_max, util_mean,
                      np.log1p(pins_box), [np.log1p(_drive(m)) if m else 0.0 for m in drv_macro],
                      np.log((rm + 1) / (hpwl + 1))], 1) if N else np.zeros((0, len(NET_F)))

    names = [L.net_names[i] for i in keep]
    y = np.stack([L.net_wl[keep], [P.total_c[n] for n in names], [P.coupling_c[n] for n in names],
                  [P.res[n] for n in names]], 1) if N else np.zeros((0, 4))
    return {"cell_x": cell_x.astype(np.float32), "net_x": net_x.astype(np.float32), "tile_x": tile_x.astype(np.float32),
            "B01": B01, "B12": B12, "A2": A2, "y": y.astype(np.float64), "hpwl": hpwl, "rmst": rm, "degree": deg,
            "net_names": names, "grid": (nx, ny), "die": L.die, "keep": np.array(keep, int)}
