"""Amendment 8: which labels omitted hard-macro current, and its effect on PSM's restored network -> data/macro_current_audit.json."""
import json, glob
from pathlib import Path
import numpy as np
from chiptdl import pdn, pg_export as P, pdn_validate as V
from chiptdl.dataset import LEF, macro_lefs
from chiptdl.layout import read_lef
from chiptdl.pdn_dataset import locate
from chiptdl.runs import resolve
M = read_lef(LEF, *macro_lefs())
blocks = {k for k, m in M.items() if m.cls.upper().startswith("BLOCK")}
print("BLOCK masters known:", blocks)
# 1) every label in data/pdn: which have BLOCK instances, and how much current was omitted
idx = {}
for f in ("data/index.json", "data/macro_index.json", "data/v2/index.json"):
    d = json.load(open(f))
    for r in d.get("runs") or d.get("units"):
        idx.setdefault(r["run"], r)
rows = []
for npz in sorted(glob.glob("data/pdn/*.npz")):
    run = Path(npz).stem
    r = idx[run]
    dpath = resolve(r["def"])
    # cheap scan of COMPONENTS for BLOCK masters
    macs = []
    with pdn._open(dpath) as fh:
        sec = False
        for line in fh:
            if line.startswith("COMPONENTS"):
                sec = True
            elif line.startswith("END COMPONENTS"):
                break
            elif sec and line.lstrip().startswith("- "):
                t = line.split()
                if len(t) > 2 and t[2] in blocks:
                    macs.append(t[1])
    if not macs:
        continue
    ex, _ = locate(dpath)
    pw = pdn.read_instance_power(ex / "instance_power.txt")
    z = np.load(npz)
    i_mac = sum(pw.get(m, 0.0) for m in macs) / pdn.VDD
    rows.append({"run": run, "design": r["design"], "macros": len(macs), "macro_mA": 1e3 * i_mac,
                 "label_mA": 1e3 * float(z["inj"].sum()), "share_of_total": i_mac / (i_mac + float(z["inj"].sum()))})
for x in rows:
    print(f"{x['design']:10s} macros {x['macros']} omitted {x['macro_mA']:.4f} mA of {x['macro_mA']+x['label_mA']:.4f} mA ({100*x['share_of_total']:.1f}%)")
# 2) effect on the label (model-free): PSM restored network with vs without the macro sinks, on the 9 macro runs
eff = []
for R in sorted(glob.glob(str(Path.home() / "die-studio/runs/farmshare/macro-dose/2026*"))):
    R = Path(R)
    d = next(R.glob("orfs/results/*/*/base/6_final.def*"))
    net = P.read(P._find(R / "die_pg/BUMPS", "pg_VDD.sp"))
    comps = pdn.read_def_pdn(d)[4]
    macs = {i for i, (m, *_r) in comps.items() if m in blocks}
    if not macs:
        continue
    mac = np.array([t.split("/")[0] in macs for t in net.sink_term])
    rn, _ = V.restore(net, V._def_vias(d))
    v1, c1 = P.solve(rn)
    keep = ~mac
    rn0 = P.Net(rn.names, rn.layer, rn.x_um, rn.y_um, rn.iterm, rn.r_u, rn.r_v, rn.ohm, rn.sink_node[keep],
                rn.sink_amps[keep], [t for t, k in zip(rn.sink_term, keep) if k], rn.src_node, rn.src_volts, 0, 0)
    v0, c0 = P.solve(rn0)
    wire = ~(rn.iterm[rn.r_u] | rn.iterm[rn.r_v])
    a1, a0 = np.abs(c1[wire]), np.abs(c0[wire])
    e = {"design": R.name.split("-")[1], "worst_with_uV": 1e6 * (1.8 - v1.min()), "worst_without_uV": 1e6 * (1.8 - v0.min()),
         "cur_mae_pct_of_max": 100 * float(np.abs(a1 - a0).mean() / a1.max()),
         "max_branch_change_pct_of_max": 100 * float(np.abs(a1 - a0).max() / a1.max())}
    k = max(1, int(0.1 * len(a1)))
    t1, t0 = set(np.argsort(-a1)[:k]), set(np.argsort(-a0)[:k])
    e["top10_f1_without_vs_with"] = len(t1 & t0) / k
    eff.append(e)
    print(e, flush=True)
Path("data/macro_current_audit.json").write_text(json.dumps({"labels": rows, "effect_psm_restored": eff}, indent=1))
