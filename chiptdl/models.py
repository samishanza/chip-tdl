"""Combinatorial-complex networks for per-net parasitics, with matched ablations.

Every model predicts, per net, a residual on log(physics estimate) for the four labels. Message passing (one layer):
    net  <- net  + MLP[net,  mean of its cells (B01^T),  RUDY-weighted mean of its tiles (B12)]
    cell <- cell + MLP[cell, mean of its nets (B01)]
    tile <- tile + MLP[tile, RUDY-weighted sum of its nets (B12^T), mean of its 4 neighbours (A2)]
Variants switch ranks off (the weights for a missing rank are not built, and hidden width is raised to match size):
    ccnn      cells + nets + tiles            (the TDL model)
    hgnn      cells + nets                    (hypergraph; ablation without the tile rank)
    tilenet   nets + tiles                    (ablation without the cell rank)
    mlp       nets only, no messages
Layer design follows the combinatorial-complex message passing of Hajij et al. 2023 / TopoModelX (MIT; Read, not
copied); the residual-on-physics head and soft-clipped features follow TopoDeep (same author).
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


class CCNN(nn.Module):
    def __init__(self, fc, fn, ft, out=4, hidden=64, layers=3, cells=True, tiles=True, messages=True):
        super().__init__()
        self.cells, self.tiles, self.messages, self.L = cells, tiles, messages, layers
        h = hidden
        self.en = mlp(fn, h, h)
        if messages and cells:
            self.ec = mlp(fc, h, h)
            self.up_c = nn.ModuleList(mlp(2 * h, h, h) for _ in range(layers))
        if messages and tiles:
            self.et = mlp(ft, h, h)
            self.up_t = nn.ModuleList(mlp(3 * h, h, h) for _ in range(layers))
        k = 1 + (cells and messages) + (tiles and messages)
        self.up_n = nn.ModuleList(mlp(k * h, h, h) for _ in range(layers))
        self.norm = nn.ModuleList(nn.LayerNorm(h) for _ in range(layers))
        self.head = mlp(h + fn, h, out)

    def forward(self, g):
        xn = g["net_x"]
        n = self.en(xn)
        c = self.ec(g["cell_x"]) if self.messages and self.cells else None
        t = self.et(g["tile_x"]) if self.messages and self.tiles else None
        for i in range(self.L):
            parts = [n]
            if c is not None:
                parts.append(torch.sparse.mm(g["C2N"], c))  # mean over a net's cells
            if t is not None:
                parts.append(torch.sparse.mm(g["T2N"], t))  # RUDY-weighted mean over a net's tiles
            n_new = n + self.up_n[i](torch.cat(parts, 1))
            if c is not None:
                c = c + self.up_c[i](torch.cat([c, torch.sparse.mm(g["N2C"], n)], 1))
            if t is not None:
                t = t + self.up_t[i](torch.cat([t, torch.sparse.mm(g["N2T"], n), torch.sparse.mm(g["T2T"], t)], 1))
            n = self.norm[i](n_new)
        return self.head(torch.cat([n, xn], 1))


VARIANTS = {"ccnn": dict(cells=True, tiles=True), "hgnn": dict(cells=True, tiles=False),
            "tilenet": dict(cells=False, tiles=True), "mlp": dict(cells=False, tiles=False, messages=False)}


def build(kind, fc, fn, ft, target_params=None, layers=3):
    """The variant at the hidden width whose parameter count is closest to target_params (or 64 for ccnn)."""
    kw = VARIANTS[kind]
    if target_params is None:
        return CCNN(fc, fn, ft, hidden=64, layers=layers, **kw)
    best = min(range(16, 257, 2), key=lambda h: abs(n_params(CCNN(fc, fn, ft, hidden=h, layers=layers, **kw)) - target_params))
    return CCNN(fc, fn, ft, hidden=best, layers=layers, **kw)


def n_params(m):
    return sum(p.numel() for p in m.parameters())
