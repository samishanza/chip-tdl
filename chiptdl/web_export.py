"""Export results for the web viewer (web/). Everything shown in the app comes from files this script writes; it reads
only the result JSONs and prediction files the experiments already produced. Nothing is recomputed or invented here.

    .venv/bin/python -m chiptdl.web_export            # writes web/public/data/

Outputs (gitignored, rebuilt on demand):
  summary.json         the freeze summary page (docs/research/2026-11-30-summary.md, parsed verbatim into blocks for the
                       Findings view), hypotheses, Track A intervals, Track P intervals, PCG curves, PDN label agreement
  pdn/index.json       one entry per exported PDN item (run, k, design, set, sizes, scale)
  pdn/<run>_k<k>.bin   uint16 little-endian columns: x, y (on the item's bbox), layer, truth drop, then one column per
                       model (seed 0). Drops are quantised on [0, CLIP x worst true drop]; values above clip saturate.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "web/public/data"
TAG = ROOT / "data/preds/p_main"
TAG2 = ROOT / "data/preds/p2_main"
CX = ROOT / "data/pdn_cx"
CLIP = 4.0
MODELS = ("node", "node_pe", "cell", "cell_scr")
P2_MODELS = ("cell", "node", "strap_base")  # shown as p2:<name>
BIG_KS = (0, 2, 4)  # ws16x16 only, to keep the download small

# Hypothesis status is copied from the pre-registration and the results notes; the app links each one to its note.
HYPOTHESES = [
    {"id": "A-H1", "track": "A", "status": "killed", "note": "2026-11-27-trackA-controls.md",
     "claim": "Higher-order cells beat the best matched-information baseline by 20% on in-family controls",
     "evidence": "c2 ties hgnn_pool on cim16x4 and ws16x16 and loses on ws8x8; in-family wins (-17%, -15%) miss the 20% bar."},
    {"id": "A-H2", "track": "A", "status": "killed", "note": "2026-11-28-trackA-results.md",
     "claim": "Tile and voxel levels carry information the hypergraph cannot be given",
     "evidence": "A matched baseline ties or beats TDL on every real target but one (cim16x4 vias, RUDY shown), and there the scramble keeps the gain. GBDT is best on the ws arrays."},
    {"id": "A-H3", "track": "A", "status": "killed", "note": "2026-11-28-trackA-results.md",
     "claim": "Coupling capacitance is the exception (win with RUDY hidden)",
     "evidence": "Ties plain hgnn on all 4 sets; ties hgnn_pool in-family; where it beats hgnn_pool (ws arrays), GBDT beats it."},
    {"id": "A-H4", "track": "A", "status": "untested", "note": "2026-11-28-trackA-results.md",
     "claim": "Any remaining gain sits where routing interaction is strong",
     "evidence": "Not tested: no remaining gain over the best baseline to localise."},
    {"id": "P-H1", "track": "P", "status": "killed", "note": "2026-11-28-trackP-results.md",
     "claim": "Faces carry information a node model cannot be given",
     "evidence": "Holds on cim16x4 (real holes). On ws8x8 and ws16x16 the scrambled complex keeps the current-MAE gain; every model is worse than predicting zero there."},
    {"id": "P-H2", "track": "P", "status": "killed", "note": "2026-11-28-trackP-results.md",
     "claim": "The gain grows with holes (synthetic cutouts)",
     "evidence": "Spearman of gap vs k: +0.2, -0.6, +0.7, +0.9; the rule needed <= -0.8."},
    {"id": "P-H3", "track": "P", "status": "killed", "note": "2026-11-28-trackP-results.md",
     "claim": "Learning beats PCG at matched time on ws16x16",
     "evidence": "Inference 3-4 s vs exact 0.24 s; warm starts add 13-25% Jacobi iterations. Predicted at registration."},
    {"id": "P2-H1", "track": "P2", "status": "supported", "note": "2026-11-28-trackP2-results.md",
     "claim": "A learned residual on a strap-level solve helps at scale",
     "evidence": "cell and node + residual beat strap_base and zero on ws8x8 and ws16x16 current MAE at every k (ws16x16: cell 0.72% vs base 2.31%, zero 2.65%). No speed case: 1.9-3.0 s vs 0.24 s exact."},
    {"id": "P2-H2", "track": "P2", "status": "supported", "note": "2026-11-28-trackP2-results.md",
     "claim": "Faces help the residual on every held-out design",
     "evidence": "cell beats node_pe and its scramble on current MAE and F1 on all 3 held-out designs. About half the gain (33-47%) survives the scramble; one layout per design."},
    {"id": "P2-H3", "track": "P2", "status": "killed", "note": "2026-11-29-trackP2-H3-results.md",
     "claim": "Faces help more with real macro holes",
     "evidence": "Reversed: on 12 Die Studio runs (0/1/2/4 macros x 3 placements) the cell - node_pe gap shrinks with macro count (rho +0.8; 4-vs-0 +0.47 [+0.20, +0.74]). Faces still win at every count."},
]


def _load(p):
    p = ROOT / p
    return json.loads(p.read_text()) if p.exists() else None


def _track_a():
    out = {}
    for tag in ("r3_r1_shown", "r3_r1_hidden", "r3_r2_shown", "r3_r2_hidden"):
        d = _load(f"data/ci_{tag}.json")
        if d:
            out[tag] = {"draws": d["draws"], "sets": {s: {k: v[k] for k in ("unit", "units", "models", "gaps")}
                                                       for s, v in d["sets"].items()}}
    return out


def _pcg():
    p, m = _load("data/results_p_pcg.json"), _load("data/results_p_main.json")
    if not p:
        return None
    key = f"{p['run']}_k0"
    curves = {n: [[round(t, 5), round(e, 6)] for t, e in c["time_err_pct"]] for n, c in p["curves"].items()}
    ci = _load("data/ci_p_main.json")["sets"]["ws16x16/unseen_design|k0"]["models"]
    pts = {k: {"infer_s": float(np.median([s["infer_s"][key] for s in v["seeds"]])),
               "drop_nmae_pct": ci[k]["drop_nmae_pct"][0]} for k, v in m["models"].items()}
    return {"design": p["design"], "free_nodes": p["free_nodes"], "exact_s": p["exact_s"], "ilu_setup_s": p["ilu_setup_s"],
            "iters": {n: c["iters_to_1e-8"] for n, c in p["curves"].items()}, "curves": curves, "models": pts,
            "warm": p["warm"]}


def _p2():
    c, m = _load("data/ci_p2_main.json"), _load("data/results_p2_main.json")
    if not c:
        return None
    key = f"{json.loads((TAG2 / 'sets.json').read_text())['ws16x16/unseen_design'][0]}_k0"
    infer = {k: float(np.median([s["infer_s"][key] for s in v["seeds"] if key in s.get("infer_s", {})]))
             for k, v in m["models"].items() if any(key in s.get("infer_s", {}) for s in v["seeds"])}
    b = {r["key"]: r for r in _load("data/pdn_base_index.json")}[key]
    mac = _load("data/ci_p2_macro.json")
    if mac:
        mac = {"draws": mac["draws"], "h3": mac["layout"]["P2-H3"], "block_h3": mac["block"]["P2-H3"],
               "sets": {k.split("|")[0]: v for k, v in mac["layout"]["sets"].items()}}
    return {"draws": c["draws"], "sets": c["sets"], "infer_s": infer, "base_s": b["total_s"],
            "exact_s": _load("data/results_p_pcg.json")["exact_s"], "macro": mac}


def _labels():
    runs = [r for r in _load("data/pdn_index.json")["runs"] if "skip" not in r]
    keep = ("run", "design", "nodes", "edges", "b0", "b1_skeleton", "worst_uV", "psm_worst_uV", "worst_ratio", "heatmap_r")
    return [{k: r.get(k) for k in keep} for r in runs]


def _q(v, hi):
    return np.clip(np.round(v / hi * 65535), 0, 65535).astype("<u2")


def export_pdn():
    (OUT / "pdn").mkdir(parents=True, exist_ok=True)
    sets = json.loads((TAG / "sets.json").read_text())
    truth = np.load(TAG / "truth.npz")
    preds = {m: np.load(TAG / f"{m}_s0.npz") for m in MODELS}
    preds |= {f"p2:{m}": np.load(TAG2 / f"{m}_s0.npz") for m in P2_MODELS}
    names = list(preds)
    cxi = {(r["run"], r["k"]): r for r in json.loads((ROOT / "data/pdn_cx_index.json").read_text())}
    items = []
    for s, runs in sets.items():
        for r in runs:
            design = s.split("/")[0]
            for k in (BIG_KS if design == "ws16x16" else range(5)):
                key = f"{r}_k{k}"
                z = np.load(CX / f"{key}.npz")
                nodes, itot = z["nodes"], float(z["inj"].sum())
                to_uv = itot * 1e6
                t = truth[key] * to_uv
                hi = max(float(t.max()), 1e-12) * CLIP
                lo_xy, hi_xy = nodes[:, 1:].min(0), nodes[:, 1:].max(0)
                span = np.maximum(hi_xy - lo_xy, 1e-9)
                cols = [_q(nodes[:, 1] - lo_xy[0], span[0]), _q(nodes[:, 2] - lo_xy[1], span[1]),
                        nodes[:, 0].astype("<u2"), _q(t, hi)] + [_q(preds[m][key] * to_uv, hi) for m in names]
                np.concatenate(cols).tofile(OUT / "pdn" / f"{key}.bin")
                c = cxi[(r, k)]
                items.append({"key": key, "run": r, "k": k, "design": design, "set": s, "n": int(len(nodes)),
                              "bbox": [*map(float, lo_xy), *map(float, hi_xy)], "drop_hi_uV": hi,
                              "worst_uV": float(t.max()), "b1": c["b1"], "faces": c["F"], "models": names})
    (OUT / "pdn/index.json").write_text(json.dumps({"clip": CLIP, "items": items}))
    return items


SUMMARY_MD = ROOT / "docs/research/2026-11-30-summary.md"


def _summary_page(path=SUMMARY_MD):
    """The summary note as blocks, text unchanged, so the site shows exactly what the note says. Supports the subset the
    note uses: # / ## headings, paragraphs, - and 1. lists (continuation lines joined), and pipe tables."""
    blocks, para = [], []
    lines = path.read_text().splitlines()

    def flush():
        if para:
            blocks.append({"t": "p", "text": " ".join(para)})
            para.clear()

    i = 0
    while i < len(lines):
        ln = lines[i]
        if not ln.strip():
            flush()
        elif ln.startswith("#"):
            flush()
            lvl = len(ln) - len(ln.lstrip("#"))
            blocks.append({"t": f"h{lvl}", "text": ln[lvl:].strip()})
        elif ln.startswith("|"):
            flush()
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(set(c) <= set("-: ") for c in cells):
                    rows.append(cells)
                i += 1
            blocks.append({"t": "table", "head": rows[0], "rows": rows[1:]})
            continue
        elif ln.startswith("- ") or (ln[:1].isdigit() and ". " in ln[:4]):
            flush()
            kind = "ul" if ln.startswith("- ") else "ol"
            items = []
            while i < len(lines) and lines[i].strip():
                l2 = lines[i]
                if l2.startswith("- ") or (l2[:1].isdigit() and ". " in l2[:4]):
                    items.append(l2.split(" ", 1)[1].strip())
                else:
                    items[-1] += " " + l2.strip()
                i += 1
            blocks.append({"t": kind, "items": items})
            continue
        else:
            para.append(ln.strip())
        i += 1
    flush()
    return {"source": str(path.relative_to(ROOT)), "blocks": blocks}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cip = _load("data/ci_p_main.json")
    summary = {"page": _summary_page(), "hypotheses": HYPOTHESES, "track_a": _track_a(),
               "track_p": {"draws": cip["draws"], "sets": cip["sets"], "P-H2": cip["P-H2"]},
               "track_p2": _p2(), "pcg": _pcg(), "labels": _labels()}
    (OUT / "summary.json").write_text(json.dumps(summary))
    items = export_pdn()
    size = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file())
    print(f"summary + {len(items)} PDN items, {size / 1e6:.1f} MB in {OUT}")


if __name__ == "__main__":
    main()
