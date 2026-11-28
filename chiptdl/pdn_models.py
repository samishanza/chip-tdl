"""Track P models (Amendment 2). Every variant predicts the normalised node drop d' = drop / I_total (ohm). Branch
currents follow by Ohm, I' = -g * B1^T d', so KVL is exact for every model; KCL enters only as the shared soft loss.

  node      node + edge states on the conductance-weighted grid: nodes <- (weighted adjacency, incident edges),
            edges <- their two nodes. A node GNN with edge features.
  node_pe   `node` with extra node inputs (random-walk encodings, shortest-path resistance to a source, face count,
            b1); the structure is identical to `node`.
  cell      `node` plus 2-cells: faces <- their boundary edges, edges <- their cofaces (upper adjacency), using the
            B2 face incidences.
  cell_scr  `cell` with B2 scrambled by degree-preserving rewiring (the same face sizes and edge degrees, wrong edges).
"""
from __future__ import annotations

import torch
from torch import nn

from chiptdl.models_v2 import mlp, n_params


def spmm(a, x):
    return torch.sparse.mm(a, x)


class PNet(nn.Module):
    def __init__(self, fn, fe, ff, hidden=64, layers=4, cells=False, resid=False):
        super().__init__()
        h, self.L, self.cells, self.resid = hidden, layers, cells, resid
        self.en, self.ee = mlp(fn, h, h), mlp(fe, h, h)
        self.up0 = nn.ModuleList(mlp(3 * h, h, h) for _ in range(layers))
        self.up1 = nn.ModuleList(mlp((3 if cells else 2) * h, h, h) for _ in range(layers))
        self.ln0 = nn.ModuleList(nn.LayerNorm(h) for _ in range(layers))
        self.ln1 = nn.ModuleList(nn.LayerNorm(h) for _ in range(layers))
        if cells:
            self.ef = mlp(ff, h, h)
            self.up2 = nn.ModuleList(mlp(2 * h, h, h) for _ in range(layers))
            self.ln2 = nn.ModuleList(nn.LayerNorm(h) for _ in range(layers))
        self.head = mlp(h + fn, h, 1)

    def forward(self, g):
        x0 = g["nx"]
        h0, h1 = self.en(x0), self.ee(g["ex"])
        h2 = self.ef(g["fx"]) if self.cells else None
        for i in range(self.L):
            m0 = torch.cat([h0, spmm(g["A0"], h0), spmm(g["S_ne"], h1)], 1)
            m1 = [h1, spmm(g["S_en"], h0)]
            if self.cells:
                m1.append(spmm(g["S_ef"], h2))
                h2 = self.ln2[i](h2 + self.up2[i](torch.cat([h2, spmm(g["S_fe"], h1)], 1)))
            h1 = self.ln1[i](h1 + self.up1[i](torch.cat(m1, 1)))
            h0 = self.ln0[i](h0 + self.up0[i](m0))
        out = self.head(torch.cat([h0, x0], 1)).squeeze(1)
        if self.resid:  # Track P2: base + residual (µV, linear head), in the target's normalised units
            return (g["base"] + out * g["uv"]) * (1 - g["src"])
        return nn.functional.softplus(out) * (1 - g["src"])


def build(kind, dims, layers, target=None, resid=False):
    fn, fe, ff = dims
    cells = kind in ("cell", "cell_scr")

    def make(h):
        return PNet(fn, fe, ff, hidden=h, layers=layers, cells=cells, resid=resid)
    if target is None:
        return make(64)
    return make(min(range(16, 257, 2), key=lambda h: abs(n_params(make(h)) - target)))
