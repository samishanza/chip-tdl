"""Label validation against OpenROAD PSM with via positions restored (amendment log, 2026-11-29, Amendment 8).

PSM does not put a node at each via: it attaches the via to an existing nearby node on each layer (up to ~2.7 um away;
`~/die-studio/docs/solutions/2026-11-29-psm-via-snapping.md`). chip-tdl's labels put every via at its DEF position.
The reference for validation is therefore PSM's own exported network (`pg_VDD.sp`) with each via moved back to its
DEF position, solved exactly. Everything else in PSM's network (resistances, sinks, sources) is kept.

This restore is written independently of Die Studio's `scripts/pdn_mismatch/unsnap.py`: it takes each via's true
position from the DEF (the nearest DEF via of the same layer pair), not from a rule about which end moved.
For each PSM via resistor between two metal layers, both ends are moved to the DEF position. A node there is reused,
or the same-layer wire piece through that point is split, with its resistance divided by length.

    .venv/bin/python -m chiptdl.pdn_validate <run dir> --label data/pdn/<run>.npz [--sources BUMPS]

Prints the label's worst drop, PSM raw (as exported), and PSM restored; the gate is |label / restored - 1| <= 1%.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from chiptdl import pdn, pg_export as P

GATE = 0.01
MATCH_UM = 6.0  # a PSM via is matched to a DEF via of its layer pair within this distance
METALS = ("met1", "met2", "met3", "met4", "met5")


def _def_vias(def_path):
    _, vias, vdefs, _, _, _ = pdn.read_def_pdn(def_path)
    out = defaultdict(list)
    for name, x, y in vias:
        if name in vdefs:
            bot, top, _ = vdefs[name]
            out[(bot, top)].append((x, y))
    return {k: np.array(v) for k, v in out.items()}


def restore(net: P.Net, def_vias, iterms: bool = False) -> tuple[P.Net, dict]:
    """Move PSM's snapped vias back to their DEF positions. iterms=True (diagnostic, amendment log 2026-11-29,
    Amendment 9) also moves each cell-pin link (ITermNode -> met1, 1 mOhm) whose met1 end PSM snapped to a nearby
    node back to the met1 rail point at the pin position (the ITermNode's own x, y)."""
    names = list(net.names)
    layer, xs, ys = list(net.layer), list(net.x_um), list(net.y_um)
    ru, rv, oh = list(net.r_u), list(net.r_v), list(net.ohm)
    at = {(layer[i], round(xs[i] * 1000), round(ys[i] * 1000)): i for i in range(len(names)) if layer[i] in METALS}
    # same-layer wire pieces by (layer, axis, line coordinate)
    lines = defaultdict(list)

    def add_piece(k):
        a, b = ru[k], rv[k]
        if layer[a] != layer[b] or layer[a] not in METALS:
            return
        if round(ys[a] * 1000) == round(ys[b] * 1000):
            lines[(layer[a], "h", round(ys[a] * 1000))].append(k)
        elif round(xs[a] * 1000) == round(xs[b] * 1000):
            lines[(layer[a], "v", round(xs[a] * 1000))].append(k)

    for k in range(len(ru)):
        add_piece(k)

    def node_at(l, x, y):
        key = (l, round(x * 1000), round(y * 1000))
        if key in at:
            return at[key]
        for axis, c, t, crd in (("h", key[2], key[1], xs), ("v", key[1], key[2], ys)):
            for k in lines.get((l, axis, c), []):
                a, b = ru[k], rv[k]
                ta, tb = round(crd[a] * 1000), round(crd[b] * 1000)
                if min(ta, tb) < t < max(ta, tb):
                    f = abs(t - ta) / abs(tb - ta)
                    new = len(names)
                    names.append(f"Restored_{l}_{key[1]}_{key[2]}"), layer.append(l), xs.append(key[1] / 1000)
                    ys.append(key[2] / 1000)
                    at[key] = new
                    r0 = oh[k]
                    rv[k], oh[k] = new, r0 * f
                    ru.append(new), rv.append(b), oh.append(r0 * (1 - f))
                    add_piece(len(ru) - 1)
                    return new
        return None

    st = defaultdict(int)
    dist = []
    for k in range(len(net.ohm)):
        a, b = ru[k], rv[k]
        la, lb = layer[a], layer[b]
        if la == lb or la not in METALS or lb not in METALS:
            continue
        lo, hi = (a, b) if METALS.index(la) < METALS.index(lb) else (b, a)
        pair = (layer[lo], layer[hi])
        cand = def_vias.get(pair)
        mid = np.array([(xs[lo] + xs[hi]) / 2, (ys[lo] + ys[hi]) / 2])
        if cand is None or not len(cand):
            st["no_def_via_of_pair"] += 1
            continue
        d = np.abs(cand - mid).sum(1)
        j = int(d.argmin())
        if d[j] > MATCH_UM:
            st["unmatched"] += 1
            continue
        tx, ty = cand[j]
        moved = False
        for end in (lo, hi):
            if round(xs[end] * 1000) == round(tx * 1000) and round(ys[end] * 1000) == round(ty * 1000):
                continue
            n_ = node_at(layer[end], tx, ty)
            if n_ is None:
                st["no_piece_through_true_point"] += 1
                continue
            if ru[k] == end:
                ru[k] = n_
            else:
                rv[k] = n_
            moved = True
            dist.append(abs(xs[end] - tx) + abs(ys[end] - ty))
        st["moved" if moved else "already_at_def"] += 1
    if iterms:
        idist = []
        is_it = lambda i: i < len(net.iterm) and bool(net.iterm[i])  # restored nodes are never ITerm nodes
        for k in range(len(net.ohm)):
            a, b = ru[k], rv[k]
            if is_it(a) == is_it(b):
                continue
            it, m1 = (a, b) if is_it(a) else (b, a)
            if layer[m1] != "met1":
                continue
            if round(xs[m1] * 1000) == round(xs[it] * 1000) and round(ys[m1] * 1000) == round(ys[it] * 1000):
                st["iterm_already_at_pin"] += 1
                continue
            n_ = node_at("met1", xs[it], ys[it])
            if n_ is None:
                st["iterm_no_rail_at_pin"] += 1
                continue
            idist.append(abs(xs[m1] - xs[it]) + abs(ys[m1] - ys[it]))
            if ru[k] == m1:
                ru[k] = n_
            else:
                rv[k] = n_
            st["iterm_moved"] += 1
        st["iterm_move_um_median"] = float(np.median(idist)) if idist else 0.0
        st["iterm_move_um_max"] = float(np.max(idist)) if idist else 0.0
    a = np.asarray
    out = P.Net(names, a(layer), a(xs), a(ys), np.r_[net.iterm, np.zeros(len(names) - len(net.names), bool)],
                a(ru, np.int64), a(rv, np.int64), a(oh, float), net.sink_node, net.sink_amps, net.sink_term,
                net.src_node, net.src_volts, net.unparsed, net.bpin)
    st = dict(st)
    st["end_move_um_median"] = float(np.median(dist)) if dist else 0.0
    st["end_move_um_max"] = float(np.max(dist)) if dist else 0.0
    st["nodes_added"] = len(names) - len(net.names)
    return out, st


def worst(net: P.Net, drop_sinks=None):
    if drop_sinks is not None:
        keep = ~drop_sinks
        net = P.Net(net.names, net.layer, net.x_um, net.y_um, net.iterm, net.r_u, net.r_v, net.ohm,
                    net.sink_node[keep], net.sink_amps[keep], [t for t, k in zip(net.sink_term, keep) if k],
                    net.src_node, net.src_volts, net.unparsed, net.bpin)
    v, _ = P.solve(net)
    return float(net.src_volts.max() - v.min())


def validate(run_dir, label_npz, sources="BUMPS", macro_insts=(), iterms=False) -> dict:
    run_dir = Path(run_dir)
    d = run_dir / "die_pg" / sources
    def_path = next(run_dir.glob("orfs/results/*/*/base/6_final.def*"))
    net = P.read(P._find(d, "pg_VDD.sp"))
    z = np.load(label_npz)
    lab = float(z["drop"].max())
    macro = np.array([t.split("/")[0] in set(macro_insts) for t in net.sink_term], bool)
    raw = worst(net)
    rnet, st = restore(net, _def_vias(def_path), iterms)
    res_ = worst(rnet)
    out = {"run": run_dir.name, "label_worst_uV": 1e6 * lab, "psm_raw_worst_uV": 1e6 * raw,
           "psm_restored_worst_uV": 1e6 * res_, "ratio_raw": lab / raw, "ratio_restored": lab / res_,
           "restore": st, "macro_sinks": int(macro.sum()), "macro_mA": 1e3 * float(net.sink_amps[macro].sum())}
    if macro.any():
        r2 = worst(rnet, macro)
        out["psm_restored_no_macro_worst_uV"] = 1e6 * r2
        out["ratio_restored_no_macro"] = lab / r2
    out["pass"] = bool(abs(out["ratio_restored"] - 1) <= GATE)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run_dir")
    ap.add_argument("--label", required=True)
    ap.add_argument("--sources", default="BUMPS")
    ap.add_argument("--macro", nargs="*", default=(), help="macro instance names (reported without their sinks too)")
    a = ap.parse_args()
    print(json.dumps(validate(a.run_dir, a.label, a.sources, a.macro), indent=1))


if __name__ == "__main__":
    main()
