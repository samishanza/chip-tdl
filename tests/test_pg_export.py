"""chiptdl.pg_export: a hand-solvable network, failure cases, and Die Studio's sample export (skipped if absent)."""
import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from chiptdl import pg_export as P, pdn

SP = """* Netlist for VDD on default

* Resistive network
R0 Node_met5_0_0 Node_met1_0_0 R=1.0
R1 Node_met1_0_0 Node_met1_1000_0 R=2.0
R2 Node_met1_1000_0 Node_met1_2000_0 R=2.0
R3 Node_met1_2000_0 Node_met1_2000_0x R=1.0
R4 ITermNode_li1_1000_0 Node_met1_1000_0 R=1.000000e-03
R5 BPinNode_met5_3000_0 Node_met5_0_0 R=1.0
* Sink for u1/VPWR
I0 ITermNode_li1_1000_0 0 DC 1e-3
* Sink for u2/VPWR
I1 Node_met1_2000_0 0 DC -1e-4

V0 Node_met5_0_0 0 DC 1.800000

* Footer
.OPTION NUMDGT=6
.OP
.END
"""


def _write(tmp_path, text, name="pg_VDD.sp.gz"):
    with gzip.open(tmp_path / name, "wt") as fh:
        fh.write(text)
    return tmp_path / name


def test_hand_solved(tmp_path):
    net = P.read(_write(tmp_path, SP))
    assert net.unparsed == 1 and net.bpin == 1  # "Node_met1_2000_0x" does not match the name pattern
    v, cur = P.solve(net)
    i = {s: k for k, s in enumerate(net.names)}
    # 0.9 mA net flows through R0 (1 ohm) and R1 (2 ohm); -0.1 mA flows on through R2 (2 ohm)
    assert v[i["Node_met1_0_0"]] == pytest.approx(1.8 - 0.9e-3)
    assert v[i["Node_met1_1000_0"]] == pytest.approx(1.8 - 0.9e-3 - 1.8e-3)
    assert v[i["Node_met1_2000_0"]] == pytest.approx(1.8 - 2.7e-3 + 0.2e-3)
    assert v[i["ITermNode_li1_1000_0"]] == pytest.approx(1.8 - 2.7e-3 - 1e-6)
    assert P.kcl(net, v, cur)["max_node_residual_rel"] < 1e-9  # rounding through the 1 mOhm terminal resistor


def test_floating_component_raises(tmp_path):
    txt = SP.replace("* Footer", "R9 Node_met1_9000_0 Node_met1_9500_0 R=1.0\n* Footer")
    with pytest.raises(ValueError, match="no source"):
        P.solve(P.read(_write(tmp_path, txt)))


def test_pass_check_uses_psm_terminals(tmp_path):
    _write(tmp_path, SP.replace("R3 Node_met1_2000_0 Node_met1_2000_0x R=1.0\n", ""))
    worst = 2.7e-3 + 1e-6  # at the terminal node
    rows = "Instance,Terminal,Layer,X location,Y location,Voltage\nu1,VPWR,li1,1.0000,0.0000,{:.6f}\n"
    (tmp_path / "inst_voltage.csv").write_text(rows.format(1.8 - worst))
    r = P.check(tmp_path)
    assert r["pass"] and r["psm_terminals"]["matched"] == 1 and r["worst_drop_rel_diff"] < 1e-3
    (tmp_path / "inst_voltage.csv").write_text(rows.format(1.8 - 1.02 * worst))  # PSM 2% worse: fails at 1%
    assert not P.check(tmp_path)["pass"]


def test_to_pdn_folds_terminals(tmp_path):
    net = P.read(_write(tmp_path, SP.replace("R3 Node_met1_2000_0 Node_met1_2000_0x R=1.0\n", "")))
    p = pdn.solve(P.to_pdn(net))
    assert len(p.nodes) == 5 and p.inj.sum() == pytest.approx(0.9e-3)
    assert p.drop.max() == pytest.approx(2.7e-3)  # the 1 mOhm terminal resistor is folded away (1 uV)


SAMPLE = Path.home() / "die-studio/runs/farmshare/macro-dose/sample-export-k0"


@pytest.mark.skipif(not (SAMPLE / "pg_VDD.sp.gz").exists(), reason="Die Studio sample export not present")
def test_die_studio_sample():
    meta = json.loads((SAMPLE / "meta.json").read_text())
    r = P.check(SAMPLE, psm_printed=meta["psm_worst_drop_v_printed"])
    assert (r["nodes"], r["resistors"], r["sinks"], r["sources"]) == \
        (meta["nodes"], meta["resistors"], meta["sinks"], meta["sources_v"])
    assert r["pass"] and r["unparsed_node_names"] == 0 and r["negative_sinks"] == 12
    assert r["exact_worst_drop_v"] == pytest.approx(meta["exact_worst_drop_v"], rel=1e-9)
    assert r["psm_terminals"]["matched"] == r["psm_terminals"]["points"]
    assert r["psm_terminals"]["max_abs_dv_v"] < 2e-6  # PSM writes 6 decimals
    assert r["kcl"]["max_node_residual_rel"] < 1e-8
    net = P.read(SAMPLE / "pg_VDD.sp.gz")
    v, _ = P.solve(net)
    z = np.load(SAMPLE / "node_voltage.npz")
    idx = {s: i for i, s in enumerate(net.names)}
    assert np.abs(v[[idx[s] for s in z["node_name"]]] - z["v"]).max() < 1e-9  # agrees with Die Studio's own solve


@pytest.mark.skipif(not (SAMPLE / "pg_VDD.sp.gz").exists(), reason="Die Studio sample export not present")
def test_export_is_not_a_planar_embedding():
    # PSM puts via-stack nodes up to ~5 um off the crossing, so the export cannot carry the face rule; b1 is computed
    # from the DEF (chiptdl.beta1 --def), labels from the export
    from chiptdl import beta1 as B
    p = P.to_pdn(P.read(SAMPLE / "pg_VDD.sp.gz"))
    assert B.beta1(p)["planar_gap"] > 0
