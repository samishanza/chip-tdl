"""Amendment 8: validate the 12 v1 macro-dose labels against PSM with vias restored -> data/validate_v1_restored.json."""
import json, glob
from pathlib import Path
from chiptdl import pdn_validate as V, pdn
from chiptdl.dataset import LEF, macro_lefs
from chiptdl.layout import read_lef
M = read_lef(LEF, *macro_lefs())
out = []
for R in sorted(glob.glob(str(Path.home() / "die-studio/runs/farmshare/macro-dose/2026*"))):
    R = Path(R)
    d = next(R.glob("orfs/results/*/*/base/6_final.def*"))
    comps = pdn.read_def_pdn(d)[4]
    macs = [i for i, (m, *_r) in comps.items() if m in M and M[m].cls.upper().startswith("BLOCK")]
    r = V.validate(R, f"data/pdn/macro-dose__{R.name}.npz", "BUMPS", macs)
    out.append(r)
    print(R.name.split("-")[1], f"label {r['label_worst_uV']:.2f} raw {r['psm_raw_worst_uV']:.2f} restored {r['psm_restored_worst_uV']:.2f}"
          f" ratio_raw {r['ratio_raw']:.4f} ratio_restored {r['ratio_restored']:.4f} no_macro {r.get('ratio_restored_no_macro', float('nan')):.4f}"
          f" pass {r['pass']} {r['restore']}", flush=True)
Path("data/validate_v1_restored.json").write_text(json.dumps(out, indent=1))
