"""3D combinatorial-complex network for per-layer routing: cells, nets, and voxels (tile x metal layer).

One layer:
    net   <- net   + MLP[net, mean of cells, and for each metal layer k the RUDY-weighted mean of the net's voxels on k]
    cell  <- cell  + MLP[cell, mean of nets]
    voxel <- voxel + MLP[voxel, RUDY-weighted sum of nets over it, mean of in-layer neighbours, mean of the voxels
                         directly above and below]
Variants (matched parameter count by hidden width):
    ccnn3d    full: cells + nets + voxels, lateral and vertical voxel messages
    flat3d    voxels with lateral messages only (layers never exchange messages): ablation of the 3D coupling
    ccnn2d    2D tiles (no layer resolution in the complex): the first-round CCNN
    hgnn      cells + nets
    mlp       nets only
"""
from __future__ import annotations

import torch
from torch import nn

from chiptdl.models import mlp, n_params


class CCNN3D(nn.Module):
    def __init__(self, fc, fn, fv, out, hidden=64, layers=3, n_layers=4, cells=True, vox="3d", messages=True):
        super().__init__()
        self.cells, self.vox, self.messages, self.L, self.K = cells, vox, messages, layers, n_layers
        h = hidden
        self.en = mlp(fn, h, h)
        if messages and cells:
            self.ec = mlp(fc, h, h)
            self.up_c = nn.ModuleList(mlp(2 * h, h, h) for _ in range(layers))
        k = 1
        if messages and cells:
            k += 1
        if messages and vox in ("3d", "flat"):
            self.ev = mlp(fv, h, h)
            self.up_v = nn.ModuleList(mlp((4 if vox == "3d" else 3) * h, h, h) for _ in range(layers))
            k += n_layers
        if messages and vox == "2d":
            self.ev = mlp(fv, h, h)
            self.up_v = nn.ModuleList(mlp(3 * h, h, h) for _ in range(layers))
            k += 1
        self.up_n = nn.ModuleList(mlp(k * h, h, h) for _ in range(layers))
        self.norm = nn.ModuleList(nn.LayerNorm(h) for _ in range(layers))
        self.head = mlp(h + fn, h, out)

    def forward(self, g):
        xn = g["net_x"]
        n = self.en(xn)
        c = self.ec(g["cell_x"]) if self.messages and self.cells else None
        v = None
        if self.messages and self.vox in ("3d", "flat"):
            v = self.ev(g["vox_x"])
            T = v.shape[0] // self.K
        elif self.messages and self.vox == "2d":
            v = self.ev(g["tile_x"])
        for i in range(self.L):
            parts = [n]
            if c is not None:
                parts.append(torch.sparse.mm(g["C2N"], c))
            if v is not None and self.vox == "2d":
                parts.append(torch.sparse.mm(g["T2N"], v))
            elif v is not None:
                parts += [torch.sparse.mm(g["T2N"], v[k * T:(k + 1) * T]) for k in range(self.K)]
            n_new = n + self.up_n[i](torch.cat(parts, 1))
            if c is not None:
                c = c + self.up_c[i](torch.cat([c, torch.sparse.mm(g["N2C"], n)], 1))
            if v is not None:
                if self.vox == "2d":
                    msg = [torch.sparse.mm(g["N2T"], n), torch.sparse.mm(g["T2T"], v)]
                else:
                    nt = torch.sparse.mm(g["N2T"], n)
                    msg = [nt.repeat(self.K, 1), torch.sparse.mm(g["V_lat"], v)]
                    if self.vox == "3d":
                        msg.append(torch.sparse.mm(g["V_vert"], v))
                v = v + self.up_v[i](torch.cat([v] + msg, 1))
            n = self.norm[i](n_new)
        return self.head(torch.cat([n, xn], 1))


VARIANTS3D = {"ccnn3d": dict(cells=True, vox="3d"), "flat3d": dict(cells=True, vox="flat"),
              "ccnn2d": dict(cells=True, vox="2d"), "hgnn": dict(cells=True, vox="none"),
              "mlp": dict(cells=False, vox="none", messages=False)}


def build3d(kind, fc, fn, fv, ft, out, target_params=None):
    kw = VARIANTS3D[kind]
    fvv = ft if kw["vox"] == "2d" else fv

    def make(h):
        return CCNN3D(fc, fn, fvv, out, hidden=h, **kw)
    if target_params is None:
        return make(64)
    return make(min(range(16, 257, 2), key=lambda h: abs(n_params(make(h)) - target_params)))
