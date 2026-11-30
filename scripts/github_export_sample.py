"""Amendment 9: the stratified, pre-seeded sample of GitHub runs for PSM-export validation.

Frame: the 549 runs of data/v2/index.json (P2's 110 labelled runs are among them). Strata: the four
multi-layout families (mac8, ws2x2, ws3x3, ws4x4) and the four one-layout designs. All four one-layout designs are
taken, cim16x4 first. The remaining 26 are allocated to the families in proportion to their size (largest remainder)
and drawn without replacement with numpy default_rng(SEED), runs sorted by name within each family.

    .venv/bin/python scripts/github_export_sample.py   # -> docs/research/2026-11-29-github-export-sample.json
"""
import json
from pathlib import Path

import numpy as np

SEED, N = 20261129, 30
ROOT = Path(__file__).resolve().parents[1]
_ix = json.loads((ROOT / "data/v2/index.json").read_text())
runs = _ix.get("runs") or _ix["units"]
fam = {}
for r in runs:
    fam.setdefault(r["design"], []).append(r["run"])
singles = [d for d in ("cim16x4", "ws8x8", "ws16x16", "array4x4") if d in fam]
assert all(len(fam[d]) == 1 for d in singles)
multi = sorted(d for d in fam if d not in singles)
left = N - len(singles)
size = np.array([len(fam[d]) for d in multi], float)
quota = left * size / size.sum()
alloc = np.floor(quota).astype(int)
for i in np.argsort(-(quota - alloc), kind="stable")[: left - alloc.sum()]:
    alloc[i] += 1
rng = np.random.default_rng(SEED)
order = [{"run": fam[d][0], "design": d, "stratum": d} for d in singles]
for d, n in zip(multi, alloc):
    pick = rng.choice(len(fam[d]), int(n), replace=False)
    order += [{"run": sorted(fam[d])[i], "design": d, "stratum": d} for i in sorted(pick)]
by = {r["run"]: r for r in runs}
for o in order:
    o["def"] = by[o["run"]]["def"]
out = {"seed": SEED, "frame": "data/v2/index.json", "frame_runs": len(runs),
       "allocation": {**{d: 1 for d in singles}, **{d: int(n) for d, n in zip(multi, alloc)}},
       "family_sizes": {d: len(v) for d, v in fam.items()}, "sample": order}
(ROOT / "docs/research/2026-11-29-github-export-sample.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out["allocation"]), len(order))
