"""95% bootstrap intervals for the saved per-net test predictions (data/preds/<tag>/), and paired model gaps.

    .venv/bin/python -m chiptdl.stats r1 [--gap ccnn:hgnn] [--draws 2000]
    .venv/bin/python -m chiptdl.stats r2_share --gap ccnn3d:hgnn

Resampling is hierarchical: seeds with replacement, then units with replacement. The unit is the layout when a test
set has several (mac8: 13), and the net when it has one (ws8x8, ws16x16, cim16x4). A net-level interval is narrower
than a design-level one and says nothing about other designs; it is labelled as such. Every metric used is a ratio of
per-net sums (MAPE, layer-split error, F1), so a draw is a sum over the resampled units.
Gaps are paired: the same seed indices and units are drawn for both models, and the gap is A minus B (negative = A
has lower error; for F1, positive = A better).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R1_EPS = np.array([1.0, 0.1, 0.05, 1.0])
R1_LABELS = ("wl_um", "c_total_ff", "c_coupling_ff", "r_ohm")
K = 4


def _sums_r1(pred, y):
    """Per net: for each label, (|e|/y * mask, mask)."""
    m = y > R1_EPS
    e = np.where(m, np.abs(pred - y) / np.where(m, y, 1), 0)
    return {f"{lab}_mape_pct": (e[:, i], m[:, i].astype(float)) for i, lab in enumerate(R1_LABELS)}


def _sums_r2(pred, y):
    ty, tp = y[:, :K].sum(1), pred[:, :K].sum(1)
    m = ty > 1.0
    sp_ = pred[:, :K] / np.maximum(tp[:, None], 1e-9)
    sy = y[:, :K] / np.maximum(ty[:, None], 1e-9)
    d = np.where(m, 0.5 * np.abs(sp_ - sy).sum(1), 0)
    up_t = (y[:, 2:K].sum(1) >= 5.0).astype(float)
    up_p = (pred[:, 2:K].sum(1) >= 5.0).astype(float)
    vm = y[:, K] > 1.0
    ve = np.where(vm, np.abs(pred[:, K] - y[:, K]) / np.where(vm, y[:, K], 1), 0)
    return {"layer_err_pct": (d, m.astype(float)), "upper_f1": (2 * up_t * up_p, up_t + up_p),
            "vias_mape_pct": (ve, vm.astype(float))}


def _sums_ctrl(pred, y):
    e = np.abs(pred[:, 0] - y[:, 0])
    return {"mae_x100": (e, np.ones_like(e))}


def load(tag):
    d = ROOT / "data/preds" / tag
    truth = dict(np.load(d / "truth_s0.npz"))
    models = {}
    for f in sorted(d.glob("*_s*.npz")):
        kind, seed = f.stem.rsplit("_s", 1)
        if kind == "truth":
            continue
        models.setdefault(kind, {})[int(seed)] = dict(np.load(f))
    return truth, models


def run(tag, gaps, draws=2000, seed=0):
    idx = json.loads((ROOT / "data/index.json").read_text())["runs"]
    from chiptdl.protocol import splits

    sp_ = splits(idx)
    truth, models = load(tag)
    sums = (_sums_ctrl if tag.startswith("r3_c") else _sums_r1 if tag.startswith(("r1", "r3_r1")) else _sums_r2)
    sets = sorted({sp_[k][1] for k in truth})
    rng = np.random.default_rng(seed)
    out = {"tag": tag, "draws": draws, "sets": {}}
    for s in sets:
        lays = [k for k in truth if sp_[k][1] == s]
        unit = "layout" if len(lays) > 1 else "net"
        # per model, per seed, per metric: numerator and denominator per unit
        per = {}
        for kind, seeds in models.items():
            per[kind] = []
            for sd in sorted(seeds):
                st = {}
                for k in lays:
                    for name, (num, den) in sums(seeds[sd][k], truth[k]).items():
                        st.setdefault(name, ([], []))
                        if unit == "layout":
                            st[name][0].append(num.sum()), st[name][1].append(den.sum())
                        else:
                            st[name][0].extend(num), st[name][1].extend(den)
                per[kind].append({n: (np.asarray(a), np.asarray(b)) for n, (a, b) in st.items()})
        ref = next(iter(per))
        n_units = len(next(iter(per[ref][0].values()))[0])
        metrics = list(per[ref][0])
        res = {"unit": unit, "units": n_units, "models": {}, "gaps": {}}
        draws_u = [rng.integers(0, n_units, n_units) for _ in range(draws)]
        draws_s = {kind: [rng.integers(0, len(per[kind]), len(per[kind])) for _ in range(draws)] for kind in per}
        maxs = max(len(v) for v in per.values())
        draws_shared = [rng.integers(0, maxs, maxs) for _ in range(draws)]

        def stat(kind, name, u, ss):
            vals = []
            for si in ss:
                a, b = per[kind][si][name]
                vals.append(100 * a[u].sum() / max(b[u].sum(), 1e-12) if not name.endswith("f1") else a[u].sum() / max(b[u].sum(), 1e-12))
            return float(np.mean(vals))

        allu = np.arange(n_units)
        for kind in per:
            res["models"][kind] = {}
            for name in metrics:
                point = stat(kind, name, allu, range(len(per[kind])))
                bs = [stat(kind, name, draws_u[i], draws_s[kind][i]) for i in range(draws)]
                res["models"][kind][name] = [round(point, 3), round(float(np.percentile(bs, 2.5)), 3),
                                             round(float(np.percentile(bs, 97.5)), 3)]
        for a, b in gaps:
            if a not in per or b not in per:
                continue
            res["gaps"][f"{a}-{b}"] = {}
            for name in metrics:
                point = stat(a, name, allu, range(len(per[a]))) - stat(b, name, allu, range(len(per[b])))
                bs = []
                for i in range(draws):
                    ss = draws_shared[i]
                    bs.append(stat(a, name, draws_u[i], ss % len(per[a])) - stat(b, name, draws_u[i], ss % len(per[b])))
                lo, hi = np.percentile(bs, [2.5, 97.5])
                res["gaps"][f"{a}-{b}"][name] = [round(point, 3), round(float(lo), 3), round(float(hi), 3),
                                                 "tie" if lo <= 0 <= hi else ("A better" if (hi < 0) != name.endswith("f1") else "B better")]
        out["sets"][s] = res
    (ROOT / f"data/ci_{tag}.json").write_text(json.dumps(out, indent=1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--gap", action="append", default=[])
    ap.add_argument("--draws", type=int, default=2000)
    a = ap.parse_args()
    out = run(a.tag, [tuple(g.split(":")) for g in a.gap], a.draws)
    for s, r in out["sets"].items():
        print(f"{s}  (unit = {r['unit']}, n = {r['units']})")
        for kind, ms in r["models"].items():
            print(f"  {kind:10s}", "  ".join(f"{n} {v[0]:.2f} [{v[1]:.2f}, {v[2]:.2f}]" for n, v in ms.items()))
        for g, ms in r["gaps"].items():
            print(f"  gap {g:14s}", "  ".join(f"{n} {v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}] {v[3]}" for n, v in ms.items()))


if __name__ == "__main__":
    main()
