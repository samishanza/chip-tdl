"""Reader and exact solve for Die Studio's power-network export (OpenROAD PSM `write_pg_spice`), with the pass check.

Format: ~/die-studio/docs/formats/pdn-export.md. One export folder per run (`.../base/die_pg/<SOURCE_TYPE>/`):
`pg_VDD.sp(.gz)` (PSM's network: R, I and V lines), `inst_voltage.csv(.gz)` (PSM's per-terminal voltages) and
others. This reader is written independently of Die Studio's `backend/parsers/pg_spice.py`, so each checks the other.

  - R lines are resistors (parallel duplicates are kept; they add). An `ITermNode_*` joins the grid through 1 mOhm.
  - I lines draw their current from the node to ground, as written (a few are slightly negative; kept).
  - V lines are the sources PSM used, held at exactly their voltage (no series resistance).
  - Node names `Node_<layer>_<x>_<y>` / `ITermNode_<layer>_<x>_<y>`, x and y in DEF units (1000 per um). The sample
    also has `BPinNode_met5_*` (the VDD block pins; not in the format doc): read as grid nodes and counted.

The **pass check** (Amendment 6, kept by the user 2026-11-29): the exact worst drop is within 1% of PSM's worst
drop. PSM's worst drop is read from its own per-terminal voltages (`inst_voltage`), VDD - min voltage, which carries
more digits than the printed report; a printed value can be passed as well and is reported. PSM's terminal voltages
are also compared node by node and reported (not gating).

    .venv/bin/python -m chiptdl.pg_export <export dir> [--psm-printed 0.0218] [--out label.npz]
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from chiptdl import pdn

PASS_REL = 0.01
DBU = 1000.0
_NAME = re.compile(r"^(ITermNode|BPinNode|Node)_([A-Za-z0-9]+)_(-?\d+)_(-?\d+)$")


@dataclass
class Net:
    names: list[str]
    layer: np.ndarray  # (N,) str
    x_um: np.ndarray
    y_um: np.ndarray
    iterm: np.ndarray  # (N,) bool: an instance-terminal node
    r_u: np.ndarray
    r_v: np.ndarray
    ohm: np.ndarray
    sink_node: np.ndarray
    sink_amps: np.ndarray
    sink_term: list[str]
    src_node: np.ndarray
    src_volts: np.ndarray
    unparsed: int
    bpin: int = 0


def _open(p):
    p = Path(p)
    return gzip.open(p, "rt") if p.suffix == ".gz" else open(p)


def _find(d: Path, stem: str) -> Path:
    for s in (stem + ".gz", stem):
        if (d / s).exists():
            return d / s
    raise FileNotFoundError(d / stem)


def read(path) -> Net:
    ids: dict[str, int] = {}

    def nid(s):
        i = ids.get(s)
        if i is None:
            i = ids[s] = len(ids)
        return i

    ru, rv, oh, sn, sa, st, vn, vv = [], [], [], [], [], [], [], []
    term = ""
    with _open(path) as fh:
        for line in fh:
            c = line[:1]
            if c == "*":
                if line.startswith("* Sink for "):
                    term = line[11:].strip()
                continue
            if c not in ("R", "I", "V"):
                continue
            t = line.split()
            if c == "R":
                if len(t) != 4 or not t[3].startswith("R="):
                    raise ValueError(f"bad R line: {line.strip()}")
                ru.append(nid(t[1])), rv.append(nid(t[2])), oh.append(float(t[3][2:]))
            else:
                if len(t) != 5 or t[2] != "0" or t[3] != "DC":
                    raise ValueError(f"bad {c} line: {line.strip()}")
                if c == "I":
                    sn.append(nid(t[1])), sa.append(float(t[4])), st.append(term)
                    term = ""
                else:
                    vn.append(nid(t[1])), vv.append(float(t[4]))
    names = list(ids)
    lay, xs, ys, it, bad, bp = [], [], [], [], 0, 0
    for s in names:
        m = _NAME.match(s)
        if not m:
            bad += 1
            lay.append(""), xs.append(np.nan), ys.append(np.nan), it.append(False)
            continue
        lay.append(m.group(2)), xs.append(int(m.group(3)) / DBU), ys.append(int(m.group(4)) / DBU)
        it.append(m.group(1) == "ITermNode")
        bp += m.group(1) == "BPinNode"
    a = np.asarray
    if (a(oh) <= 0).any():
        raise ValueError("non-positive resistance")
    return Net(names, a(lay), a(xs), a(ys), a(it, bool), a(ru, np.int64), a(rv, np.int64), a(oh, float),
               a(sn, np.int64), a(sa, float), st, a(vn, np.int64), a(vv, float), bad, bp)


def _laplacian(n, u, v, g):
    return sp.coo_matrix((np.r_[g, g, -g, -g], (np.r_[u, v, u, v], np.r_[u, v, v, u])), shape=(n, n)).tocsr()


def solve(net: Net):
    """Exact node voltages (V) and resistor currents (A, r_u -> r_v). Sources are held at their voltage. Raises if
    any connected component has no source (the system would be singular)."""
    n = len(net.names)
    g = 1.0 / net.ohm
    G = _laplacian(n, net.r_u, net.r_v, g)
    ncomp, lab = sp.csgraph.connected_components(G, directed=False)
    has_src = np.zeros(ncomp, bool)
    has_src[lab[net.src_node]] = True
    if not has_src.all():
        raise ValueError(f"{int((~has_src).sum())} of {ncomp} components have no source")
    fixed = np.zeros(n, bool)
    fixed[net.src_node] = True
    v = np.zeros(n)
    v[net.src_node] = net.src_volts
    b = np.zeros(n)
    np.add.at(b, net.sink_node, -net.sink_amps)  # a sink draws its current out of the node
    f = ~fixed
    v[f] = spla.spsolve(G[f][:, f].tocsc(), b[f] - G[f][:, fixed] @ v[fixed])
    return v, g * (v[net.r_u] - v[net.r_v])


def kcl(net: Net, v, cur) -> dict:
    n = len(net.names)
    out = np.zeros(n)
    np.add.at(out, net.r_u, cur)
    np.add.at(out, net.r_v, -cur)
    np.add.at(out, net.sink_node, net.sink_amps)
    src = np.zeros(n, bool)
    src[net.src_node] = True
    tot = float(net.sink_amps.sum())
    return {"total_sink_a": tot, "source_supply_a": float(out[src].sum()),
            "max_node_residual_rel": float(np.abs(out[~src]).max() / abs(tot)) if tot else 0.0}


def psm_terminals(path):
    """PSM per-terminal voltages: {(layer, x_dbu, y_dbu): volts}; terminals at one point share a node and a voltage."""
    out, spread = {}, 0.0
    with _open(path) as fh:
        for r in csv.DictReader(fh):
            k = (r["Layer"], round(float(r["X location"]) * DBU), round(float(r["Y location"]) * DBU))
            val = float(r["Voltage"])
            if k in out:
                spread = max(spread, abs(out[k] - val))
            out[k] = min(out.get(k, val), val)
    return out, spread


def check(d, psm_printed=None) -> dict:
    """Read, solve and check one export folder. `pass` is the 1% worst-drop check against PSM."""
    d = Path(d)
    net = read(_find(d, "pg_VDD.sp"))
    vdd = float(net.src_volts.max())
    v, cur = solve(net)
    exact = vdd - float(v.min())
    res = {"dir": str(d), "nodes": len(net.names), "resistors": len(net.ohm), "sinks": len(net.sink_amps),
           "sources": len(net.src_node), "source_volts": sorted(set(net.src_volts.round(9).tolist())),
           "unparsed_node_names": net.unparsed, "bpin_nodes": net.bpin, "negative_sinks": int((net.sink_amps < 0).sum()),
           "exact_worst_drop_v": exact, "exact_worst_drop_iterm_v": vdd - float(v[net.iterm].min()),
           "kcl": kcl(net, v, cur)}
    tv = d / "inst_voltage.csv.gz" if (d / "inst_voltage.csv.gz").exists() else d / "inst_voltage.csv"
    psm = None
    if tv.exists():
        term, spread = psm_terminals(tv)
        psm = vdd - min(term.values())
        key = {(net.layer[i], round(net.x_um[i] * DBU), round(net.y_um[i] * DBU)): i for i in np.flatnonzero(net.iterm)}
        hit = [(key[k], val) for k, val in term.items() if k in key]
        dv = np.abs(np.array([v[i] - val for i, val in hit])) if hit else np.array([np.nan])
        res["psm_terminals"] = {"points": len(term), "matched": len(hit), "max_abs_dv_v": float(dv.max()),
                                "max_dv_rel_to_worst_drop": float(dv.max() / psm) if psm else None,
                                "same_point_spread_v": spread}
        res["psm_worst_drop_v"] = psm
    if psm_printed is not None:
        res["psm_worst_drop_printed_v"] = psm_printed
        res["printed_rel_diff"] = abs(exact - psm_printed) / psm_printed
        psm = psm if psm is not None else psm_printed
    if psm is None:
        res["pass"], res["why"] = False, "no PSM worst drop (inst_voltage missing, none printed given)"
    else:
        res["worst_drop_rel_diff"] = abs(exact - psm) / psm
        res["pass"] = bool(res["worst_drop_rel_diff"] <= PASS_REL)
    return res


def to_pdn(net: Net, net_name="VDD") -> pdn.PDN:
    """The export as chip-tdl's PDN. Each ITermNode (joined to exactly one grid node through 1 mOhm) is folded into that
    node and its sinks move with it; parallel resistors add. Edge kind comes from the node layers (same layer: wire on
    that metal; across layers: via keyed by the lower metal). Width is not in the export: NaN for wires, 1 for vias.
    Sources must all be at VDD (chip-tdl's PDN holds sources at VDD)."""
    if not np.allclose(net.src_volts, pdn.VDD):
        raise ValueError(f"sources not all at {pdn.VDD} V")
    grid = ~net.iterm
    gi = np.full(len(net.names), -1)
    gi[grid] = np.arange(grid.sum())
    join = np.full(len(net.names), -1)
    for a, b in ((net.r_u, net.r_v), (net.r_v, net.r_u)):
        m = net.iterm[a] & ~net.iterm[b]
        join[a[m]] = b[m]
    if (join[net.iterm] < 0).any():
        raise ValueError("an instance-terminal node has no grid neighbour")
    host = np.where(net.iterm, join, np.arange(len(net.names)))
    keep = ~(net.iterm[net.r_u] | net.iterm[net.r_v])
    u, v = gi[host[net.r_u[keep]]], gi[host[net.r_v[keep]]]
    lo, hi = np.minimum(u, v), np.maximum(u, v)
    e, inv = np.unique(np.c_[lo, hi], axis=0, return_inverse=True)
    inv = inv.ravel()
    g = np.bincount(inv, 1.0 / net.ohm[keep], len(e))
    L = np.array([pdn.LAYERS.index(s) for s in net.layer[grid]])
    nodes = np.c_[L, net.x_um[grid], net.y_um[grid]].astype(float)
    la, lb = L[e[:, 0]], L[e[:, 1]]
    kind = np.where(la == lb, la, 5 + np.minimum(la, lb))
    length = np.where(la == lb, np.hypot(*(nodes[e[:, 0], 1:] - nodes[e[:, 1], 1:]).T), 0.0)
    width = np.where(la == lb, np.nan, 1.0)
    inj = np.zeros(len(nodes))
    np.add.at(inj, gi[host[net.sink_node]], net.sink_amps)
    src = np.zeros(len(nodes), bool)
    src[gi[net.src_node]] = True
    return pdn.PDN(net_name, nodes, e, g, kind, length, width, inj, src)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("dir")
    ap.add_argument("--psm-printed", type=float, default=None, help="PSM's printed worst drop, V (reported)")
    ap.add_argument("--out", default=None, help="write node voltages and branch currents (npz)")
    a = ap.parse_args()
    res = check(a.dir, a.psm_printed)
    if a.out:
        net = read(_find(Path(a.dir), "pg_VDD.sp"))
        v, cur = solve(net)
        np.savez_compressed(a.out, node_name=np.array(net.names), v=v, r_u=net.r_u, r_v=net.r_v, cur=cur,
                            src_node=net.src_node, check=json.dumps(res))
    print(json.dumps(res, indent=1))
    raise SystemExit(0 if res["pass"] else 1)


if __name__ == "__main__":
    main()
