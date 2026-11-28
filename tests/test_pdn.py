"""PDN label pipeline: exact solve on hand-checkable networks and DEF parsing."""
import numpy as np

from chiptdl import pdn


def _net(edges, g, inj, src):
    e = np.array(edges)
    n = int(e.max()) + 1
    return pdn.PDN("VDD", np.zeros((n, 3)), e, np.array(g, float), np.zeros(len(e), int), np.ones(len(e)),
                   np.ones(len(e)), np.array(inj, float), np.array(src, bool))


def test_series_resistors():
    # source 0 -- 1 S -- node 1 -- 0.5 S -- node 2, 1 mA drawn at node 2: drops 1 mV and 3 mV
    p = pdn.solve(_net([(0, 1), (1, 2)], [1.0, 0.5], [0, 0, 1e-3], [1, 0, 0]))
    assert np.allclose(p.drop, [0, 1e-3, 3e-3])
    assert np.allclose(p.cur, [1e-3, 1e-3])  # flows from source towards the load
    assert pdn.kcl_residual(p) < 1e-12


def test_mesh_kcl_kvl_and_betti():
    # 2x2 square loop plus a diagonal, sourced at one corner: currents conserve and sum to zero drop around the loop
    edges = [(0, 1), (1, 3), (0, 2), (2, 3), (0, 3)]
    p = pdn.solve(_net(edges, [1, 2, 3, 4, 5], [0, 1e-3, 2e-3, 1e-3], [1, 0, 0, 0]))
    assert pdn.kcl_residual(p) < 1e-12
    B = pdn.incidence(p)
    v = 1.8 - p.drop
    assert np.allclose(p.cur, p.g * (B.T @ v))  # Ohm on every branch, so KVL holds around every cycle
    assert pdn.betti(p) == (1, 2)


def test_def_parse(tmp_path):
    d = tmp_path / "t.def"
    d.write_text("""UNITS DISTANCE MICRONS 1000 ;
VIAS 1 ;
    - v14 + VIARULE R + CUTSIZE 200 200  + LAYERS met1 via met2  + ROWCOL 1 4  ;
END VIAS
COMPONENTS 1 ;
    - u1 sky130_fd_sc_hd__inv_1 + PLACED ( 1000 0 ) N ;
END COMPONENTS
PINS 1 ;
    - VDD + NET VDD + SPECIAL + DIRECTION INOUT + USE POWER
      + PORT
        + LAYER met2 ( -100 -100 ) ( 100 100 )
        + FIXED ( 5000 2720 ) N ;
END PINS
SPECIALNETS 1 ;
    - VDD ( PIN VDD ) + USE POWER
      + ROUTED met1 480 + SHAPE FOLLOWPIN ( 0 2720 ) ( 10000 2720 )
      NEW met2 0 + SHAPE STRIPE ( 5000 2720 ) v14 ;
END SPECIALNETS
""")
    wires, vias, vdefs, pins, comps, dbu = pdn.read_def_pdn(d)
    assert wires == [("met1", 0.48, 0.0, 2.72, 10.0, 2.72)]
    assert vias == [("v14", 5.0, 2.72)] and vdefs["v14"] == ("met1", "met2", 4)
    assert pins[0][0] == "met2" and np.allclose(pins[0][1:], (4.9, 2.62, 5.1, 2.82))
    assert comps["u1"] == ("sky130_fd_sc_hd__inv_1", 1.0, 0.0, "N")
