"""Amendment 9: a hard macro's power pin enters the label grid as a wire; its current is drawn at the pin centre."""
import glob
from pathlib import Path

import numpy as np
import pytest

from chiptdl import pdn
from chiptdl.dataset import LEF, macro_lefs
from chiptdl.layout import read_lef, place_rect

M = read_lef(LEF, *macro_lefs())
RUN = sorted(glob.glob(str(Path.home() / "die-studio/runs/farmshare/macro-dose/*dr_k1_p0*")))


def test_lef_keeps_macro_supply_pins():
    cim = M["cim_16x4_w4x4"]
    assert cim.cls == "BLOCK"
    assert cim.supply["VPWR"] == ("POWER", [("met4", 27.97, 1.0, 29.57, 140.44)])
    assert cim.supply["VGND"][0] == "GROUND"
    assert M["sky130_fd_sc_hd__inv_1"].supply["VPWR"] == ("POWER", [("met1", 0.0, 2.48, 1.38, 2.96)])
    assert "VPWR" not in cim.pins  # signal-pin centres unchanged


def test_place_rect_orientations():
    cim = M["cim_16x4_w4x4"]
    assert place_rect(10, 20, "N", cim, 27.97, 1.0, 29.57, 140.44) == pytest.approx((37.97, 21.0, 39.57, 160.44))
    # FN mirrors in x about the cell width
    assert place_rect(10, 20, "FN", cim, 27.97, 1.0, 29.57, 140.44) == pytest.approx((10 + 139.84 - 29.57, 21.0, 10 + 139.84 - 27.97, 160.44))


@pytest.mark.skipif(not RUN, reason="needs Die Studio's macro-dose run dr_k1_p0")
def test_macro_pin_build_on_dr_k1_p0():
    R = Path(RUN[0])
    d = next(R.glob("orfs/results/*/*/base/6_final.def*"))
    pw = next(R.glob("orfs/reports/*/*/base/die_extract/instance_power.txt"))
    old, dropped_old = pdn.build(d, pw, M)
    z = np.load(Path(__file__).resolve().parents[1] / f"data/pdn/macro-dose__{R.name}.npz")
    assert old.pin is None and np.array_equal(old.edges, z["edges"]) and np.allclose(old.g, z["g"])  # labels reproduce
    assert dropped_old * 1e3 == pytest.approx(0.1114, abs=1e-4)  # the CIM macro's current, omitted before
    new, dropped = pdn.build(d, pw, M, macro_pins=True)
    assert abs(dropped) < 1e-9 and new.inj.sum() == pytest.approx(old.inj.sum() + dropped_old)
    assert new.pin.sum() > 0 and set(new.kind[new.pin]) == {3}  # met4 wire pieces
    assert pdn.betti(pdn.without_pins(new)) == pdn.betti(old)  # beta_1 stays on the DEF power wiring
    assert pdn.betti(new)[1] >= pdn.betti(old)[1]
    pdn.solve(new)
    assert pdn.kcl_residual(new) < 1e-9
    # the whole macro current enters met5 through the pin's vias
    assert np.abs(new.cur[new.pin]).max() * 1e3 == pytest.approx(0.1, abs=0.02)
