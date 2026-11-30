"""Streaming readers for the three files a routed OpenROAD run leaves: LEF (cell sizes, pin centres), DEF (placement,
connectivity, routed wires) and SPEF (extracted parasitics). Tool output is data; unknown statements are skipped.

Written for chip-tdl rather than reusing Die Studio's parsers (backend/parsers/defparse.py, backend/engines/spef.py
@ d9379e2, same author): those tokenise the whole file or keep every RC node, which does not fit ws16x16 (115 MB DEF,
102 MB SPEF) in this laptop's memory. Totals are checked against Die Studio's parsers in tests/test_layout.py.
"""
from __future__ import annotations

import gzip
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class Macro:
    name: str
    cls: str
    w: float
    h: float
    pins: dict[str, tuple[float, float]] = field(default_factory=dict)  # signal pin -> centre (um, cell frame)
    obs_layers: set = field(default_factory=set)  # routing layers obstructed inside the macro (LEF OBS)
    supply: dict[str, tuple[str, list]] = field(default_factory=dict)  # POWER/GROUND pin -> (use, [(layer, x1, y1, x2, y2)]), all ports, cell frame


def read_lef(*paths: str | Path) -> dict[str, Macro]:
    """MACRO class, SIZE, per signal pin the area-weighted centre of its first PORT's rectangles, and per POWER/GROUND
    pin every rectangle of every PORT (Amendment 9: a hard macro's power pin enters the label grid)."""
    out: dict[str, Macro] = {}
    for p in paths:
        p = Path(p)
        text = gzip.decompress(p.read_bytes()).decode() if p.suffix == ".gz" else p.read_text()
        m = pin = None
        use = "SIGNAL"
        rects: list[tuple[float, float, float]] = []
        srects: list = []
        slayer = None
        in_port = done_port = in_obs = False
        for raw in text.splitlines():
            f = raw.split()
            if not f:
                continue
            k = f[0]
            if m is None:
                if k == "MACRO" and len(f) > 1:
                    m = Macro(f[1], "", 0.0, 0.0)
                continue
            if in_obs:
                if k == "LAYER" and len(f) > 1:
                    m.obs_layers.add(f[1].rstrip(";"))
                elif k == "END" and len(f) == 1:
                    in_obs = False
                continue
            if pin is None:
                if k == "OBS":
                    in_obs = True
                elif k == "CLASS" and not m.cls:
                    m.cls = " ".join(f[1:]).rstrip(";").strip()
                elif k == "SIZE" and len(f) >= 4:
                    m.w, m.h = float(f[1]), float(f[3])
                elif k == "PIN" and len(f) > 1:
                    pin, use, rects, in_port, done_port, srects = f[1], "SIGNAL", [], False, False, []
                elif k == "END" and len(f) > 1 and f[1] == m.name:
                    out[m.name] = m
                    m = None
                continue
            if k == "RECT" and slayer is not None and len(f) >= 5:  # every port, for supply pins
                srects.append((slayer,) + tuple(map(float, f[1:5])))
            if k == "USE":
                use = f[1].rstrip(";")
            elif k == "PORT":
                in_port, slayer = not done_port, None
            elif k == "LAYER" and len(f) > 1:
                slayer = f[1].rstrip(";")
            elif k == "RECT" and in_port:
                x1, y1, x2, y2 = map(float, f[1:5])
                a = max((x2 - x1) * (y2 - y1), 1e-6)
                rects.append(((x1 + x2) / 2, (y1 + y2) / 2, a))
            elif k == "END" and len(f) == 1 and in_port:
                in_port, done_port = False, True
            elif k == "END" and len(f) > 1 and f[1] == pin:
                if use in ("POWER", "GROUND") and srects:
                    m.supply[pin] = (use, srects)
                if use in ("SIGNAL", "CLOCK") and rects:
                    r = np.array(rects)
                    m.pins[pin] = (float((r[:, 0] * r[:, 2]).sum() / r[:, 2].sum()),
                                   float((r[:, 1] * r[:, 2]).sum() / r[:, 2].sum()))
                pin = None
    return out


def place_rect(x: float, y: float, orient: str, mac: Macro, x1: float, y1: float, x2: float, y2: float):
    """A cell-frame rectangle in die coordinates (both corners through place_pin)."""
    ax, ay = place_pin(x, y, orient, mac, x1, y1)
    bx, by = place_pin(x, y, orient, mac, x2, y2)
    return min(ax, bx), min(ay, by), max(ax, bx), max(ay, by)


def place_pin(x: float, y: float, orient: str, mac: Macro, px: float, py: float) -> tuple[float, float]:
    """Pin centre in die coordinates for a component at (x, y) with a DEF orientation (LEF 5.8 transforms)."""
    w, h = mac.w, mac.h
    return {"N": (x + px, y + py), "S": (x + w - px, y + h - py), "FN": (x + w - px, y + py),
            "FS": (x + px, y + h - py), "E": (x + py, y + w - px), "W": (x + h - py, y + px),
            "FE": (x + py, y + px), "FW": (x + h - py, y + w - px)}.get(orient, (x + px, y + py))


@dataclass
class Layout:
    design: str
    dbu: int
    die: tuple[float, float, float, float]
    comp_names: list[str]
    comp_macro: list[str]
    comp_xy: np.ndarray  # (C, 2) lower-left, um
    comp_orient: list[str]
    io_names: list[str]
    io_xy: np.ndarray  # (P, 2) um
    net_names: list[str]
    net_pins: list[list[tuple[int, str]]]  # per net: (component index, pin) ; component -1 - k = I/O pin k
    net_use: list[str]
    net_wl: np.ndarray  # (N,) routed wire length, um (sum of segment lengths)
    net_wl_layer: dict[str, np.ndarray]  # per routing layer
    net_vias: np.ndarray  # (N,)


_PT = re.compile(r"\(\s*(\S+)\s+(\S+)(?:\s+\S+)?\s*\)")


def read_def(path: str | Path) -> Layout:
    """COMPONENTS, PINS and NETS (with ROUTED/NEW wiring) of a DEF, read line by line."""
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    design, dbu, die = "", 1000, (0.0, 0.0, 0.0, 0.0)
    cn, cm, cxy, co = [], [], [], []
    ion, ioxy, io_net = [], [], []
    nn, npins, nuse, nwl, nvia = [], [], [], [], []
    wl_layer: dict[str, list[float]] = {}
    comp_idx: dict[str, int] = {}
    section = None
    stmt: list[str] = []
    with opener(path, "rt") as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            if section is None:
                if line.startswith("DESIGN "):
                    design = line.split()[1]
                elif line.startswith("UNITS DISTANCE MICRONS"):
                    dbu = int(line.split()[3])
                elif line.startswith("DIEAREA"):
                    v = [float(t) / dbu for t in re.findall(r"-?\d+", line)]
                    die = (v[0], v[1], v[2], v[3])
                elif line.startswith("COMPONENTS "):
                    section = "comp"
                elif line.startswith("PINS "):
                    section = "pins"
                elif line.startswith("NETS "):
                    section = "nets"
                continue
            if line.startswith("END "):
                section, stmt = None, []
                continue
            stmt.append(line)
            if not line.endswith(";"):
                continue
            s = " ".join(stmt)
            stmt = []
            if section == "comp":
                f = s.split()
                name, mac = f[1], f[2]
                m = re.search(r"\+ (?:PLACED|FIXED|COVER) \( (-?\d+) (-?\d+) \) (\w+)", s)
                if not m:
                    continue
                comp_idx[name] = len(cn)
                cn.append(name), cm.append(mac), co.append(m.group(3))
                cxy.append((int(m.group(1)) / dbu, int(m.group(2)) / dbu))
            elif section == "pins":
                f = s.split()
                net = f[f.index("+") + 2] if "NET" in f else ""
                m = re.search(r"\+ (?:PLACED|FIXED) \( (-?\d+) (-?\d+) \)", s)
                ion.append(f[1]), io_net.append(net)
                ioxy.append((int(m.group(1)) / dbu, int(m.group(2)) / dbu) if m else (np.nan, np.nan))
            elif section == "nets":
                _net(s, dbu, comp_idx, {n: i for i, n in enumerate(ion)}, nn, npins, nuse, nwl, nvia, wl_layer)
    N = len(nn)
    return Layout(design, dbu, die, cn, cm, np.array(cxy, float).reshape(-1, 2), co, ion,
                  np.array(ioxy, float).reshape(-1, 2), nn, npins, nuse, np.array(nwl, float),
                  {k: np.pad(np.array(v), (0, N - len(v))) for k, v in wl_layer.items()}, np.array(nvia, float))


def _net(s, dbu, comp_idx, io_idx, nn, npins, nuse, nwl, nvia, wl_layer):
    head, _, wiring = s.partition("+ ROUTED")
    f = head.split()
    name = f[1]
    pins = []
    for a, b in re.findall(r"\(\s*(\S+)\s+(\S+)\s*\)", head):
        if a == "PIN":
            if b in io_idx:
                pins.append((-1 - io_idx[b], b))
        elif a in comp_idx:
            pins.append((comp_idx[a], b))
    use = "SIGNAL"
    m = re.search(r"\+ USE (\w+)", s)
    if m:
        use = m.group(1)
    i = len(nn)
    nn.append(name), npins.append(pins), nuse.append(use)
    total, vias = 0.0, 0
    if wiring:
        for part in re.split(r"\bNEW\b", wiring.split("+ USE")[0].rstrip(" ;")):
            t = part.split()
            if not t:
                continue
            layer = t[0]
            pts = _PT.findall(part)
            rest = _PT.sub(" ", part).split()[1:]
            if any(tok not in ("RECT", "TAPER", "TAPERRULE", "STYLE", "MASK", "VIRTUAL") and not tok.lstrip("-").isdigit()
                   and tok not in ("(", ")") for tok in rest):
                vias += 1  # a via name after the last point
            if "RECT" in part.split():
                continue
            prev = None
            seg = 0.0
            for xs, ys in pts:
                if prev is None:
                    prev = (float(xs), float(ys))
                    continue
                x = prev[0] if xs == "*" else float(xs)
                y = prev[1] if ys == "*" else float(ys)
                seg += abs(x - prev[0]) + abs(y - prev[1])
                prev = (x, y)
            seg /= dbu
            total += seg
            arr = wl_layer.setdefault(layer, [])
            arr.extend([0.0] * (i + 1 - len(arr)))
            arr[i] += seg
    nwl.append(total)
    nvia.append(vias)


@dataclass
class Parasitics:
    total_c: dict[str, float]  # fF, *D_NET total (wire + coupling, pin caps excluded with PIN_CAP NONE)
    coupling_c: dict[str, float]  # fF, sum of this net's coupling capacitors
    res: dict[str, float]  # ohm, sum of resistors


def read_spef(path: str | Path) -> Parasitics:
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    names: dict[str, str] = {}
    cu, ru = 1.0, 1.0
    tc, cc, rr = {}, {}, {}
    cur = None
    section = None
    with opener(path, "rt") as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            if line[0] == "*":
                if line.startswith("*D_NET"):
                    _, n, c = line.split()[:3]
                    cur = names.get(n[1:], n[1:]) if n.startswith("*") else n
                    tc[cur] = float(c) * cu * 1000.0
                    cc[cur], rr[cur] = 0.0, 0.0
                    section = None
                    continue
                if line in ("*CONN", "*CAP", "*RES"):
                    section = line[1:]
                    continue
                if line == "*END":
                    cur, section = None, None
                    continue
                if line.startswith("*C_UNIT"):
                    v, u = line.split()[1:3]
                    cu = float(v) * {"PF": 1.0, "FF": 1e-3, "NF": 1e3}[u.upper()]
                elif line.startswith("*R_UNIT"):
                    v, u = line.split()[1:3]
                    ru = float(v) * {"OHM": 1.0, "KOHM": 1e3}[u.upper()]
                elif line == "*NAME_MAP":
                    section = "MAP"
                elif section == "MAP":
                    kv = line.split(None, 1)
                    if len(kv) == 2:
                        names[kv[0][1:]] = kv[1].strip().replace("\\", "")
                    else:
                        section = None
                continue
            if cur is None:
                continue
            if section == "CAP":
                p = line.split()
                if len(p) == 4:
                    cc[cur] += float(p[3]) * cu * 1000.0
            elif section == "RES":
                p = line.split()
                if len(p) >= 4:
                    rr[cur] += float(p[3]) * ru
    return Parasitics(tc, cc, rr)


@dataclass
class TechLayer:
    name: str
    direction: str  # HORIZONTAL | VERTICAL
    pitch: float  # um, in the preferred direction's perpendicular
    width: float


def read_tech_lef(path: str | Path) -> dict[str, TechLayer]:
    """ROUTING layers of a technology LEF: preferred direction, pitch (first value), default width."""
    text = Path(path).read_text()
    out, cur = {}, None
    for raw in text.splitlines():
        f = raw.split()
        if not f:
            continue
        if f[0] == "LAYER" and len(f) == 2:
            cur = {"name": f[1]}
        elif cur is not None and f[0] == "TYPE":
            cur["type"] = f[1]
        elif cur is not None and f[0] == "DIRECTION":
            cur["direction"] = f[1]
        elif cur is not None and f[0] == "PITCH":
            cur["pitch"] = float(f[1])
        elif cur is not None and f[0] == "WIDTH" and "width" not in cur:
            cur["width"] = float(f[1])
        elif cur is not None and f[0] == "END" and len(f) == 2 and f[1] == cur["name"]:
            if cur.get("type") == "ROUTING":
                out[cur["name"]] = TechLayer(cur["name"], cur.get("direction", ""), cur.get("pitch", 0.0),
                                             cur.get("width", 0.0))
            cur = None
    return out


def read_special_rects(path: str | Path) -> list[tuple[str, float, float, float, float]]:
    """SPECIALNETS wires (power stripes and follow-pin rails) as rectangles (layer, x1, y1, x2, y2) in um.
    A wire `layer width ( x y ) ( x2 y2 )` covers the segment widened by width/2; zero-width entries (via stacks)
    are skipped."""
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    out, inside, dbu = [], False, 1000
    with opener(path, "rt") as fh:
        for raw in fh:
            line = raw.strip()
            if line.startswith("UNITS DISTANCE MICRONS"):
                dbu = int(line.split()[3])
            elif line.startswith("SPECIALNETS "):
                inside = True
            elif line.startswith("END SPECIALNETS"):
                break
            elif inside:
                m = re.search(r"(?:ROUTED|NEW)\s+(\w+)\s+(\d+)\s+(?:\+ SHAPE \w+\s+)?(.*)", line)
                if not m or int(m.group(2)) == 0:
                    continue
                layer, w = m.group(1), int(m.group(2)) / dbu
                pts = _PT.findall(m.group(3))
                prev = None
                for xs, ys in pts:
                    if prev is None:
                        prev = (float(xs), float(ys))
                        continue
                    x = prev[0] if xs == "*" else float(xs)
                    y = prev[1] if ys == "*" else float(ys)
                    xa, xb = sorted((prev[0] / dbu, x / dbu))
                    ya, yb = sorted((prev[1] / dbu, y / dbu))
                    out.append((layer, xa - w / 2, ya - w / 2, xb + w / 2, yb + w / 2))
                    prev = (x, y)
    return out
