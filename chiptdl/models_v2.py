"""Round 3 model family: one class, every variant differs only in structure (pre-registration A2/A3).

Audit fixes over round 1-2 (chiptdl/models.py, models3d.py):
  - LayerNorm on every rank (cells, nets, tiles/voxels), not only nets.
  - Symmetric normalisation of every incidence, S = D_a^-1/2 B D_b^-1/2, used in both directions, so no rank's
    messages dominate or wash out by degree; log-degree stays an input feature on every rank.
  - Separate weights per neighbourhood (inputs concatenated, never summed into one operator).
  - Tile/voxel states reach the net head every layer (net <- tile/voxel messages), per metal layer for voxels.
  - Message-share logging: mean L2 norm of each part entering the net update (`last_shares`).
Variants
  mlp       nets only, no messages
  hgnn      cells <-> nets
  gcn       cells <-> cells over the clique expansion (sym-normalised), nets read their cells: a pairwise model
  tdl       cells <-> nets <-> tiles (+ tile lattice); `voxels=True`: tiles x metal layers, with optional vertical
            messages between layers
Matched-information baselines (hypergraph + pooled tile features, + random-walk encodings, trees) change the inputs,
not this class.
"""
from __future__ import annotations

import torch
from torch import nn


def mlp(i, h, o, depth=2):
    layers, d = [], i
    for _ in range(depth - 1):
        layers += [nn.Linear(d, h), nn.GELU()]
        d = h
    return nn.Sequential(*layers, nn.Linear(d, o))


def spmm(a, x):
    return torch.sparse.mm(a, x)


class TNet(nn.Module):
    def __init__(self, fc, fn, fh, out, hidden=64, layers=3, kind="tdl", voxels=False, vertical=True, n_layers=4):
        super().__init__()
        self.kind, self.vox, self.vert, self.K, self.L = kind, voxels, vertical, n_layers, layers
        h = hidden
        self.cells = kind in ("hgnn", "gcn", "tdl")
        self.high = kind == "tdl"
        self.en, self.ln_n = mlp(fn, h, h), nn.ModuleList(nn.LayerNorm(h) for _ in range(layers))
        parts = 1
        if self.cells:
            self.ec = mlp(fc, h, h)
            self.up_c = nn.ModuleList(mlp(2 * h, h, h) for _ in range(layers))
            self.ln_c = nn.ModuleList(nn.LayerNorm(h) for _ in range(layers))
            parts += 1
        if self.high:
            self.eh = mlp(fh, h, h)
            k_in = 3 + (1 if voxels and vertical else 0)  # self, nets, lattice (+ vertical)
            self.up_h = nn.ModuleList(mlp(k_in * h, h, h) for _ in range(layers))
            self.ln_h = nn.ModuleList(nn.LayerNorm(h) for _ in range(layers))
            parts += n_layers if voxels else 1
        self.up_n = nn.ModuleList(mlp(parts * h, h, h) for _ in range(layers))
        self.head = mlp(h + fn, h, out)
        self.last_shares = None

    def forward(self, g, log=False):
        xn = g["net_x"]
        n = self.en(xn)
        c = self.ec(g["cell_x"]) if self.cells else None
        t = self.eh(g["vox_x"] if self.vox else g["tile_x"]) if self.high else None
        T = t.shape[0] // self.K if (t is not None and self.vox) else None
        shares = []
        for i in range(self.L):
            parts = [n]
            if c is not None:
                parts.append(spmm(g["S_nc"], c))  # nets <- cells
            if t is not None:
                if self.vox:
                    parts += [spmm(g["S_nt"], t[k * T:(k + 1) * T]) for k in range(self.K)]
                else:
                    parts.append(spmm(g["S_nt"], t))
            if log:
                shares.append([float(p.norm(dim=1).mean()) for p in parts])
            n_new = self.ln_n[i](n + self.up_n[i](torch.cat(parts, 1)))
            if c is not None:
                msg = spmm(g["S_cc"], c) if self.kind == "gcn" else spmm(g["S_cn"], n)
                c = self.ln_c[i](c + self.up_c[i](torch.cat([c, msg], 1)))
            if t is not None:
                from_nets = spmm(g["S_tn"], n)
                if self.vox:
                    msg = [from_nets.repeat(self.K, 1), spmm(g["V_lat"], t)]
                    if self.vert:
                        msg.append(spmm(g["V_vert"], t))
                else:
                    msg = [from_nets, spmm(g["T2T"], t)]
                t = self.ln_h[i](t + self.up_h[i](torch.cat([t] + msg, 1)))
            n = n_new
        if log:
            self.last_shares = shares
        return self.head(torch.cat([n, xn], 1))


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def build(kind, dims, out, target=None, layers=3, voxels=False, vertical=True):
    fc, fn, fh = dims

    def make(h):
        return TNet(fc, fn, fh, out, hidden=h, layers=layers, kind=kind, voxels=voxels, vertical=vertical)
    if target is None:
        return make(64)
    return make(min(range(16, 321, 2), key=lambda h: abs(n_params(make(h)) - target)))
