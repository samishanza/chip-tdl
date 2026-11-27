"""The 3D extension: layout tiles stacked by routing layer into voxels (tile x metal layer).

    rank 2 (3D)  voxels    one per (tile, layer) for LAYERS (met1-met4 carry ~100% of signal wire in these runs;
                           li1 and met5 carry < 0.1% and are dropped from the labels and the stack)
    lateral      4-neighbour adjacency within a layer (A_lat)
    vertical     the same tile on the layer above / below (A_vert): where vias go
    net-voxel    a net is incident to every voxel above the tiles its bounding box covers, RUDY-weighted (as B12)

Voxel features come from the technology and the placement only: preferred direction, track capacity from the tech LEF
pitch, the fraction of the tile blocked by power stripes and rails on that layer (DEF SPECIALNETS), and the
directional RUDY demand over the capacity of all layers of that direction. Labels per net: routed wire length on each
layer of LAYERS (DEF) and the number of vias.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from chiptdl.complex import TILE
from chiptdl.layout import Layout, TechLayer

LAYERS = ("met1", "met2", "met3", "met4")
VOX_F = ("met1", "met2", "met3", "met4", "horizontal", "log_tracks", "blocked", "dir_demand_over_cap",
         "util", "pin_density", "rudy", "edge_dist", "macro_frac", "x_mm", "y_mm", "x_frac", "y_frac", "log_nets")
LABELS3D = tuple(f"wl_{l}_um" for l in LAYERS) + ("vias",)


def macro_obs_rects(L: Layout, macros: dict) -> list:
    """Macro (LEF CLASS BLOCK) footprints as obstruction rectangles on each layer the macro's LEF OBS names."""
    out = []
    for name, (x, y), o in zip(L.comp_macro, L.comp_xy, L.comp_orient):
        m = macros.get(name)
        if m is None or not m.cls.startswith("BLOCK"):
            continue
        w, h = (m.h, m.w) if o in ("E", "W", "FE", "FW") else (m.w, m.h)
        out += [(layer, x, y, x + w, y + h) for layer in m.obs_layers]
    return out


def add3d(g: dict, L: Layout, special: list, tech: dict[str, TechLayer], macros: dict | None = None) -> dict:
    special = list(special) + (macro_obs_rects(L, macros) if macros else [])
    nx, ny = g["grid"]
    x0, y0, _, _ = g["die"]
    T, K = nx * ny, len(LAYERS)
    blocked = np.zeros((K, T))
    for layer, xa, ya, xb, yb in special:
        if layer not in LAYERS:
            continue
        k = LAYERS.index(layer)
        ia, ib = int((xa - x0) // TILE), int((xb - x0) // TILE)
        ja, jb = int((ya - y0) // TILE), int((yb - y0) // TILE)
        for ii in range(max(ia, 0), min(ib, nx - 1) + 1):
            ox = min(xb, x0 + (ii + 1) * TILE) - max(xa, x0 + ii * TILE)
            for jj in range(max(ja, 0), min(jb, ny - 1) + 1):
                oy = min(yb, y0 + (jj + 1) * TILE) - max(ya, y0 + jj * TILE)
                if ox > 0 and oy > 0:
                    blocked[k, ii * ny + jj] += ox * oy
    blocked = np.clip(blocked / (TILE * TILE), 0, 1)
    horiz = np.array([tech[l].direction == "HORIZONTAL" for l in LAYERS])
    tracks = np.array([TILE / tech[l].pitch for l in LAYERS])[:, None] * (1 - blocked)  # usable tracks per tile
    tx = g["tile_x"]  # util, pin_density, rudy, rudy_h, rudy_v, edge_dist, macro_frac
    cap_h = tracks[horiz].sum(0) * TILE  # um of horizontal track per tile, summed over horizontal layers
    cap_v = tracks[~horiz].sum(0) * TILE
    dem_h, dem_v = tx[:, 3] * TILE * TILE, tx[:, 4] * TILE * TILE  # um of estimated wire per tile
    ratio_h, ratio_v = dem_h / np.maximum(cap_h, 1e-6), dem_v / np.maximum(cap_v, 1e-6)
    feats = []
    for k in range(K):
        one = np.zeros((T, K))
        one[:, k] = 1
        feats.append(np.column_stack([one, np.full(T, float(horiz[k])), np.log1p(tracks[k]), blocked[k],
                                      ratio_h if horiz[k] else ratio_v, tx[:, [0, 1, 2, 5, 6, 7, 8, 9, 10, 11]]]))
    vox_x = np.concatenate(feats).astype(np.float32)  # voxel index = k * T + tile

    A2 = g["A2"].tocsr()
    A_lat = sp.block_diag([A2] * K, format="csr")
    up = sp.eye(K, k=1) + sp.eye(K, k=-1)
    A_vert = sp.kron(up, sp.eye(T), format="csr")

    keep = g["keep"]
    y = np.stack([L.net_wl_layer[l][keep] if l in L.net_wl_layer else np.zeros(len(keep)) for l in LAYERS]
                 + [L.net_vias[keep]], 1)
    g.update({"vox_x": vox_x, "A_lat": A_lat, "A_vert": A_vert, "y3": y.astype(np.float64), "n_layers": K})
    return g
