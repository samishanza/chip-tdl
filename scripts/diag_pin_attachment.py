"""Amendment 9 diagnostic, no labels changed: does the 12-run 1% gate pass once PSM's cell-pin links are also restored?

Two parts.
1. chip-tdl side. A label draws each cell's current at the cell centre on its VDD met1 rail. Drawing it at the VPWR pin
   position instead changes nothing if every standard cell's met1 VPWR pin is centred on the cell; counted from the LEF.
2. Reference side. PSM's network with vias restored (Amendment 8), plus each cell-pin link (ITermNode -> met1) moved
   from the met1 node PSM snapped it to back to the rail point at the pin position. Gate |label / reference - 1| <= 1%.

    .venv/bin/python scripts/diag_pin_attachment.py      # -> data/diag_pin_attachment.json
"""
import glob, gzip, json
from pathlib import Path
from chiptdl import pdn_validate as V, pdn
from chiptdl.dataset import LEF, macro_lefs
from chiptdl.layout import read_lef

# 1. standard-cell VPWR met1 pin centre vs cell centre
lines = gzip.decompress(Path(LEF).read_bytes()).decode().splitlines()
cells, mac, pin, lay = {}, None, None, None
for raw in lines:
    f = raw.split()
    if not f:
        continue
    if f[0] == "MACRO":
        mac = f[1]; cells[mac] = {"w": None, "r": []}
    elif mac and f[0] == "SIZE":
        cells[mac]["w"] = float(f[1])
    elif mac and f[0] == "PIN":
        pin = f[1]
    elif pin == "VPWR" and f[0] == "LAYER":
        lay = f[1]
    elif pin == "VPWR" and f[0] == "RECT" and lay == "met1":
        cells[mac]["r"].append(tuple(map(float, f[1:5])))
    elif f[0] == "END" and len(f) > 1 and f[1] == pin:
        pin = None
with_pin = {k: v for k, v in cells.items() if v["r"] and v["w"]}
off = [k for k, v in with_pin.items()
       if abs(sum((a + c) / 2 * (c - a) for a, _, c, _ in v["r"]) / sum(c - a for a, _, c, _ in v["r"]) - v["w"] / 2) > 0.005]
full = sum(min(a for a, *_ in v["r"]) <= 1e-9 and max(c for _, _, c, _ in v["r"]) >= v["w"] - 1e-9 for v in with_pin.values())
part1 = {"cells_with_met1_vpwr": len(with_pin), "pin_centre_not_cell_centre": len(off), "pin_spans_full_width": full}
print(part1, flush=True)

# 2. reference with pin links restored
M = read_lef(LEF, *macro_lefs())
out = []
for R in sorted(glob.glob(str(Path.home() / "die-studio/runs/farmshare/macro-dose/2026*"))):
    R = Path(R)
    d = next(R.glob("orfs/results/*/*/base/6_final.def*"))
    comps = pdn.read_def_pdn(d)[4]
    macs = [i for i, (m, *_r) in comps.items() if m in M and M[m].cls.upper().startswith("BLOCK")]
    r = V.validate(R, f"data/pdn/macro-dose__{R.name}.npz", "BUMPS", macs, iterms=True)
    out.append(r)
    print(R.name.split("-")[1], f"ratio_raw {r['ratio_raw']:.4f} ratio_vias+pins {r['ratio_restored']:.4f} pass {r['pass']}",
          {k: v for k, v in r["restore"].items() if k.startswith("iterm")}, flush=True)
Path("data/diag_pin_attachment.json").write_text(json.dumps({"lef": part1, "runs": out}, indent=1))
