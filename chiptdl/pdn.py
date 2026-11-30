"""Power-delivery-network labels: the VDD grid of a routed DEF as a resistor network, solved exactly (Track B', PDN).

Deterministic, no learning. From one die-studio run it builds
  nodes     (layer, x, y): wire endpoints, via landings, and cell taps on the met1 follow-pin rails
  branches  wire pieces (R = R_sq * length / width, R_sq from OpenROAD set_layer_rc) and via cuts (R = R_cut / n_cuts, PDK setRC.tcl)
  currents  per instance, I = P_total / VDD from OpenROAD's report_power (die_extract/instance_power.txt), drawn at
            the point on the nearest VDD met1 rail below the cell centre
  sources   Dirichlet V = VDD on every node of the VDD pin's top-layer shapes (DEF PINS)
and solves G v = i (G = B diag(g) B^T restricted to free nodes). Outputs node IR drop and exact branch currents
I_e = g_e (v_u - v_v); KCL holds to solver precision and KVL holds exactly (currents come from potentials).

Checked against OpenROAD PSM (`analyze_power_grid -net VDD`) via its worst / average drop in die_extract.log and its
met1 IR-drop heatmap (10 um tiles); see `check()`. PSM's own source and resistance model is not read from its code,
so the agreement is measured, not assumed.
"""
from __future__ import annotations

import gzip
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

VDD = 1.8
LAYERS = ("met1", "met2", "met3", "met4", "met5")
# ohm/sq. OpenROAD per-um wire resistance (PDK setRC.tcl, set_layer_rc, kohm/um) times the layer's default width
# (tech LEF WIDTH). These, not the LEF RPERSQ (0.125/0.125/0.047/0.047/0.0285), reproduce PSM's worst-case drop
# (within 0.5% on cim16x4 and ws8x8, 3.5% on mac8; LEF values read ~20% low). Measured, see docs/research.
RPERSQ = {"met1": 1.20565 * 0.14, "met2": 1.22132 * 0.14, "met3": 0.166281 * 0.30, "met4": 0.168093 * 0.30,
          "met5": 0.0183558 * 1.6}
# ohm per cut, backend/pdk/sky130hd/setRC.tcl (set_layer_rc -via, kohm). Keyed by the lower metal of the via.
RCUT = {"met1": 4.5, "met2": 3.368786, "met3": 0.376635, "met4": 0.0058}
_PT = re.compile(r"\(\s*(-?\d+|\*)\s+(-?\d+|\*)(?:\s+-?\d+)?\s*\)")


@dataclass
class PDN:
    net: str
    nodes: np.ndarray  # (V, 3): layer index, x um, y um
    edges: np.ndarray  # (E, 2) node indices, oriented low -> high index
    g: np.ndarray  # (E,) conductance, S
    kind: np.ndarray  # (E,) 0..4 wire on met1..met5, 5..8 via met1-2 .. met4-5
    length: np.ndarray  # (E,) um (0 for vias)
    width: np.ndarray  # (E,) um (n cuts for vias)
    inj: np.ndarray  # (V,) current drawn, A
    src: np.ndarray  # (V,) bool, held at VDD
    drop: np.ndarray | None = None  # (V,) V
    cur: np.ndarray | None = None  # (E,) A, positive from edges[:,0] to edges[:,1]
    pin: np.ndarray | None = None  # (E,) bool, piece of a hard macro's power pin (macro_pins=True); never in beta_1


def _open(p):
    p = Path(p)
    return gzip.open(p, "rt") if p.suffix == ".gz" else open(p)


def read_def_pdn(path, net="VDD"):
    """Wires (layer, w, x1, y1, x2, y2), vias (name, x, y), via defs {name: (bottom, top, n_cuts)}, pin rects (layer,
    x1, y1, x2, y2), components {name: (macro, x, y, orient)}, dbu."""
    wires, vias, vdefs, pins, comps = [], [], {}, [], {}
    dbu, sec, cur_net, pin_cur, pin_place = 1000, None, None, None, None
    pin_rects = []
    with _open(path) as fh:
        for raw in fh:
            line = raw.strip()
            if line.startswith("UNITS DISTANCE MICRONS"):
                dbu = int(line.split()[3])
            elif re.match(r"^(VIAS|COMPONENTS|PINS|SPECIALNETS) \d+", line):
                sec = line.split()[0]
            elif line.startswith("END ") and line.split()[1] == sec:
                sec = None
            elif sec == "VIAS" and line.startswith("- "):
                name = line.split()[1]
                m = re.search(r"LAYERS (\S+) (\S+) (\S+)", line)
                rc = re.search(r"ROWCOL (\d+) (\d+)", line)
                if m:
                    vdefs[name] = (m.group(1), m.group(3), (int(rc.group(1)) * int(rc.group(2))) if rc else 1)
            elif sec == "COMPONENTS" and line.startswith("- "):
                t = line.split()
                m = re.search(r"\+ (?:PLACED|FIXED) \( (-?\d+) (-?\d+) \) (\S+)", line)
                if m:
                    comps[t[1]] = (t[2], int(m.group(1)) / dbu, int(m.group(2)) / dbu, m.group(3))
            elif sec == "PINS":
                if line.startswith("- "):
                    if pin_cur == net:
                        pins += [(l, x1 + pin_place[0], y1 + pin_place[1], x2 + pin_place[0], y2 + pin_place[1])
                                 for l, x1, y1, x2, y2 in pin_rects]
                    pin_cur, pin_rects, pin_place = line.split()[1], [], None
                for m in re.finditer(r"\+ LAYER (\S+) \( (-?\d+) (-?\d+) \) \( (-?\d+) (-?\d+) \)", line):
                    pin_rects.append((m.group(1),) + tuple(int(v) / dbu for v in m.groups()[1:]))
                m = re.search(r"\+ (?:PLACED|FIXED) \( (-?\d+) (-?\d+) \)", line)
                if m:
                    pin_place = (int(m.group(1)) / dbu, int(m.group(2)) / dbu)
            elif sec == "SPECIALNETS":
                if line.startswith("- "):
                    cur_net = line.split()[1]
                if cur_net != net:
                    continue
                m = re.search(r"(?:ROUTED|NEW)\s+(\w+)\s+(\d+)\s+(?:\+ SHAPE \w+\s+)?(.*)", line)
                if not m:
                    continue
                layer, w, rest = m.group(1), int(m.group(2)) / dbu, m.group(3)
                pts = _PT.findall(rest)
                tail = rest.rsplit(")", 1)[-1].strip().rstrip(";").strip()
                if w == 0 or (len(pts) == 1 and tail):
                    if tail:
                        vias.append((tail.split()[0], int(pts[0][0]) / dbu, int(pts[0][1]) / dbu))
                    continue
                prev = None
                for xs, ys in pts:
                    if prev is None:
                        prev = (int(xs), int(ys))
                        continue
                    nxt = (prev[0] if xs == "*" else int(xs), prev[1] if ys == "*" else int(ys))
                    wires.append((layer, w, prev[0] / dbu, prev[1] / dbu, nxt[0] / dbu, nxt[1] / dbu))
                    prev = nxt
    if pin_cur == net:
        pins += [(l, x1 + pin_place[0], y1 + pin_place[1], x2 + pin_place[0], y2 + pin_place[1])
                 for l, x1, y1, x2, y2 in pin_rects]
    return wires, vias, vdefs, pins, comps, dbu


def read_instance_power(path):
    out = {}
    with open(path) as fh:
        for line in fh:
            t = line.split()
            if len(t) == 5:
                try:
                    out[t[4]] = float(t[3])
                except ValueError:
                    pass
    return out


def build(def_path, power_path, macros, net="VDD", snap=1e-3, macro_pins=False):
    """macros: {cell master: Macro} for widths and heights (chiptdl.layout.read_lef).

    macro_pins=False (every label built before Amendment 9, and every beta_1): a hard macro (LEF CLASS BLOCK) is not
    connected and its current is dropped. macro_pins=True (Amendment 9, all labels built from now on): each of the
    macro's POWER pin rectangles on a routing layer becomes a wire on that layer (centre line along the long side, width
    the short side, R as any wire of that layer), DEF vias landing on it split it, and the macro's current I = P / VDD
    is drawn at the centre of its pin, split over its rectangles by length. This is how OpenROAD PSM models a macro pin
    (Die Studio, 2026-11-29). Pin pieces are flagged in `pin`."""
    wires, vias, vdefs, pins, comps, _ = read_def_pdn(def_path, net)
    power = read_instance_power(power_path) if power_path else {}  # no power file: topology only (no taps)
    use = "POWER" if net == "VDD" else "GROUND"
    n_grid = len(wires)
    macro_taps = []  # (layer, x, y, amps) at pin-rectangle centres
    if macro_pins:
        from chiptdl.layout import place_rect
        for inst, (mac, x, y, orient) in comps.items():
            m = macros.get(mac)
            if m is None or not m.cls.upper().startswith("BLOCK"):
                continue
            rects = [r for u, rs in m.supply.values() if u == use for r in rs if r[0] in LAYERS]
            if not rects:
                continue
            placed = [(l,) + place_rect(x, y, orient, m, *r) for l, *r in rects]
            lens = np.array([max(b - a, d - c) for _, a, c, b, d in placed])
            amps = power.get(inst, 0.0) / VDD
            for (l, xa, ya, xb, yb), L in zip(placed, lens):
                if xb - xa >= yb - ya:
                    wires.append((l, yb - ya, xa, (ya + yb) / 2, xb, (ya + yb) / 2))
                else:
                    wires.append((l, xb - xa, (xa + xb) / 2, ya, (xa + xb) / 2, yb))
                if amps > 0:
                    macro_taps.append((l, (xa + xb) / 2, (ya + yb) / 2, amps * L / lens.sum()))
    key = lambda l, x, y: (LAYERS.index(l), round(x / snap), round(y / snap))
    idx: dict = {}

    def node(l, x, y):
        k = key(l, x, y)
        if k not in idx:
            idx[k] = len(idx)
        return idx[k]

    # points that split each wire: its endpoints, vias landing on it, cell taps (met1)
    on_wire = [[] for _ in wires]
    by_layer = {l: [i for i, w in enumerate(wires) if w[0] == l] for l in LAYERS}

    def wires_at(l, x, y):
        for i in by_layer.get(l, []):
            _, w, x1, y1, x2, y2 = wires[i]
            xa, xb, ya, yb = min(x1, x2), max(x1, x2), min(y1, y2), max(y1, y2)
            if xa - w / 2 - 1e-6 <= x <= xb + w / 2 + 1e-6 and ya - w / 2 - 1e-6 <= y <= yb + w / 2 + 1e-6:
                yield i

    edges, g, kind, length, width = [], [], [], [], []
    for name, x, y in vias:
        if name not in vdefs:
            continue
        bot, top, n = vdefs[name]
        a, b = node(bot, x, y), node(top, x, y)
        edges.append((a, b)), g.append(n / RCUT[bot]), kind.append(5 + LAYERS.index(bot))
        length.append(0.0), width.append(float(n))
        for l in (bot, top):
            for i in wires_at(l, x, y):
                on_wire[i].append((x, y))
    # cell taps: nearest VDD met1 rail (horizontal follow-pin) by y, at the cell centre x
    rails = [i for i in by_layer["met1"] if abs(wires[i][3] - wires[i][5]) < 1e-9]
    rail_y = np.array([wires[i][3] for i in rails]) if rails else np.zeros(0)
    taps = []
    for inst, (mac, x, y, orient) in comps.items():
        p = power.get(inst, 0.0)
        if p <= 0 or mac not in macros or not rails:
            continue
        m = macros[mac]
        if m.cls.upper().startswith("BLOCK"):
            continue  # hard macro: modelled through its power pin when macro_pins=True, else dropped (reported)
        w_, h_ = (m.h, m.w) if orient in ("E", "W", "FE", "FW") else (m.w, m.h)
        cx, cy = x + w_ / 2, y + h_ / 2
        cand = [rails[j] for j in np.argsort(np.abs(rail_y - cy))[:3]]
        best = None
        for i in cand:
            _, w, x1, _, x2, ry = wires[i]
            if min(x1, x2) - 1e-6 <= cx <= max(x1, x2) + 1e-6:
                best = (i, ry)
                break
        if best is None:
            continue
        on_wire[best[0]].append((cx, best[1]))
        taps.append(("met1", cx, best[1], p / VDD))
    for l, x, y, a_ in macro_taps:
        for i in wires_at(l, x, y):
            if i >= n_grid:
                on_wire[i].append((x, y))
        taps.append((l, x, y, a_))
    edge_pin = []
    for i, (l, w, x1, y1, x2, y2) in enumerate(wires):
        horiz = abs(y1 - y2) < abs(x1 - x2)
        pts = {(x1, y1), (x2, y2)} | {(x, y) for x, y in on_wire[i]}
        # project split points onto the wire's centre line
        if horiz:
            ps = sorted({(px, y1) for px, _ in pts if min(x1, x2) - 1e-6 <= px <= max(x1, x2) + 1e-6} | {(x1, y1), (x2, y2)})
        else:
            ps = sorted({(x1, py) for _, py in pts if min(y1, y2) - 1e-6 <= py <= max(y1, y2) + 1e-6} | {(x1, y1), (x2, y2)}, key=lambda p: p[1])
        for (ax, ay), (bx, by) in zip(ps[:-1], ps[1:]):
            L = abs(bx - ax) + abs(by - ay)
            if L < snap:
                continue
            edges.append((node(l, ax, ay), node(l, bx, by))), g.append(w / (RPERSQ[l] * L)), kind.append(LAYERS.index(l))
            length.append(L), width.append(w), edge_pin.append(i >= n_grid)
        # a via landing projected onto the centre line must connect to its own (off-centre) node
        for x, y in on_wire[i]:
            c = (x, y1) if horiz else (x1, y)
            if key(l, x, y) != key(l, *c) and key(l, x, y) in idx:
                edges.append((node(l, *c), idx[key(l, x, y)])), g.append(1e6), kind.append(LAYERS.index(l))
                length.append(0.0), width.append(w), edge_pin.append(i >= n_grid)
    V = len(idx)
    nodes = np.zeros((V, 3))
    for (li, xi, yi), j in idx.items():
        nodes[j] = (li, xi * snap, yi * snap)
    inj = np.zeros(V)
    for l, x, y, i_a in taps:
        inj[idx[key(l, x, y)]] += i_a
    src = np.zeros(V, bool)
    for l, xa, ya, xb, yb in pins:
        li = LAYERS.index(l)
        m = (nodes[:, 0] == li) & (nodes[:, 1] >= xa - 1e-6) & (nodes[:, 1] <= xb + 1e-6) & (nodes[:, 2] >= ya - 1e-6) & (nodes[:, 2] <= yb + 1e-6)
        src |= m
    e = np.array(edges, dtype=np.int64).reshape(-1, 2)
    e.sort(1)
    g, kind, length, width = np.array(g), np.array(kind), np.array(length), np.array(width)
    pin = np.r_[np.zeros(len(e) - len(edge_pin), bool), np.array(edge_pin, bool)]  # vias come first, never pins
    # parallel branches (e.g. the same via listed twice in DEF) merge into one: conductances add, the solution is
    # unchanged, and no spurious 2-cycle enters the cycle space
    u, first, inv = np.unique(e, axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel()
    if len(u) < len(e):
        g = np.bincount(inv, g, len(u))
        width = np.where(kind[first] >= 5, np.bincount(inv, width, len(u)), width[first])
        e, kind, length, pin = u, kind[first], length[first], pin[first]
    dropped = sum(power.values()) / VDD - inj.sum()
    return PDN(net, nodes, e, g, kind, length, width, inj, src, pin=pin if macro_pins else None), dropped


def without_pins(p: PDN) -> PDN:
    """The grid without hard-macro power-pin pieces, and without nodes left with no branch: the network beta_1 is
    computed on (Amendment 9). Equal in topology to the build with macro_pins=False."""
    if p.pin is None or not p.pin.any():
        return p
    keep_e = ~p.pin
    e = p.edges[keep_e]
    used = np.zeros(len(p.nodes), bool)
    used[e.ravel()] = True
    new = -np.ones(len(p.nodes), np.int64)
    new[used] = np.arange(used.sum())
    return PDN(p.net, p.nodes[used], new[e], p.g[keep_e], p.kind[keep_e], p.length[keep_e], p.width[keep_e],
               p.inj[used], p.src[used])


def incidence(p: PDN):
    """B1 (V x E), +1 at the tail edges[:,0], -1 at the head: the node-to-branch coboundary is B1^T."""
    E = len(p.edges)
    r = np.concatenate([p.edges[:, 0], p.edges[:, 1]])
    c = np.concatenate([np.arange(E), np.arange(E)])
    v = np.concatenate([np.ones(E), -np.ones(E)])
    return sp.csr_matrix((v, (r, c)), shape=(len(p.nodes), E))


def solve(p: PDN):
    """Exact solve. Drop d = VDD - v satisfies G_ff d_f = i_f with d = 0 on sources. Sets p.drop, p.cur."""
    B = incidence(p)
    G = (B @ sp.diags(p.g) @ B.T).tocsr()
    f = ~p.src
    d = np.zeros(len(p.nodes))
    if f.any():
        d[f] = spla.spsolve(G[f][:, f].tocsc(), p.inj[f])
    p.drop = d
    p.cur = -(p.g * (B.T @ d))  # v = VDD - d, so v_u - v_v = -(d_u - d_v)
    return p


def components(p: PDN):
    """Connected components of the branch graph; nodes in a component without a source are floating."""
    B = incidence(p)
    A = (abs(B) @ abs(B).T).tocsr()
    return sp.csgraph.connected_components(A, directed=False)


def betti(p: PDN):
    """b0 and b1 of the 1-skeleton (cycle rank E - V + b0); faces are not filled here."""
    b0, _ = components(p)
    return b0, len(p.edges) - len(p.nodes) + b0


def kcl_residual(p: PDN):
    """max |net current out of a free node - injected current| (A), relative to total injection."""
    B = incidence(p)
    r = B @ p.cur  # current leaving each node along oriented branches... sign: out of tail
    f = ~p.src
    return float(np.max(np.abs(-r[f] - p.inj[f])) / max(p.inj.sum(), 1e-30))


def psm_report(log_path, net="VDD"):
    """OpenROAD PSM's IR report for `net` from a die_extract / 6_report log: worst and average drop, V."""
    txt = Path(log_path).read_text(errors="ignore")
    blocks = txt.split("########## IR report #################")
    for b in blocks[1:]:
        if re.search(rf"Net\s*:\s*{net}\b", b):
            w = re.search(r"Worstcase IR drop:\s*(\S+)", b)
            a = re.search(r"Average IR drop\s*:\s*(\S+)", b)
            return float(w.group(1)), float(a.group(1))
    return None


def tile_map(p: PDN, tile=10.0, layer="met1", how="max"):
    """Drop per tile on `layer` like PSM's heatmap CSV: {(x0, y0): value V}."""
    li = LAYERS.index(layer)
    m = p.nodes[:, 0] == li
    out: dict = {}
    for (x, y), d in zip(p.nodes[m, 1:], p.drop[m]):
        k = (np.floor(x / tile) * tile, np.floor(y / tile) * tile)
        out.setdefault(k, []).append(d)
    f = np.max if how == "max" else np.mean
    return {k: float(f(v)) for k, v in out.items()}


def read_heatmap(path):
    """PSM heatmap CSV (x0, y0, x1, y1, value uV) -> {(x0, y0): V}."""
    out = {}
    with open(path) as fh:
        next(fh)
        for line in fh:
            t = line.strip().split(",")
            if len(t) == 5:
                out[(float(t[0]), float(t[1]))] = float(t[4]) * 1e-6
    return out
