"""chiptdl.pdn_validate.restore: a via PSM attached 1 um off is moved back to its DEF position."""
import gzip

import numpy as np
import pytest

from chiptdl import pdn_validate as V, pg_export as P

# met1 rail y = 0 from x = 0..4 um; a met5 source above x = 2 joined by one met1-met5 "via". PSM attached its lower end
# to the met1 node at x = 1; the DEF via is at x = 2. A 1 mA sink sits at x = 4. Rail: 1 ohm per um.
SP = """R0 Node_met1_0_0 Node_met1_1000_0 R=1.0
R1 Node_met1_1000_0 Node_met1_4000_0 R=3.0
R2 Node_met1_1000_0 Node_met5_2000_0 R=0.0001
I0 Node_met1_4000_0 0 DC 1e-3
V0 Node_met5_2000_0 0 DC 1.8
"""


def test_restore_moves_via_to_def_position(tmp_path):
    f = tmp_path / "pg_VDD.sp.gz"
    with gzip.open(f, "wt") as fh:
        fh.write(SP)
    net = P.read(f)
    assert V.worst(net) == pytest.approx(1e-3 * (3.0 + 1e-4))  # snapped: 3 um of rail between via and sink
    rn, st = V.restore(net, {("met1", "met5"): np.array([[2.0, 0.0]])})
    assert st["moved"] == 1 and st["nodes_added"] == 1
    assert V.worst(rn) == pytest.approx(1e-3 * (2.0 + 1e-4))  # restored: 2 um, R1 split 1 : 2


# Diagnostic (Amendment 9): PSM links a cell pin (ITermNode at x = 3) to the nearest existing met1 node (x = 4). The
# rail runs 0..4 um at 1 ohm per um from a met5 source at x = 0. Restored, the link lands on the rail at x = 3.
SP_IT = """R0 Node_met1_0_0 Node_met1_4000_0 R=4.0
R1 Node_met1_0_0 Node_met5_0_0 R=0.0001
R2 ITermNode_li1_3000_0 Node_met1_4000_0 R=0.001
I0 ITermNode_li1_3000_0 0 DC 1e-3
V0 Node_met5_0_0 0 DC 1.8
"""


def test_restore_moves_cell_pin_link_to_pin_position(tmp_path):
    f = tmp_path / "pg_VDD.sp.gz"
    with gzip.open(f, "wt") as fh:
        fh.write(SP_IT)
    net = P.read(f)
    assert V.worst(net) == pytest.approx(1e-3 * (4.0 + 1e-4 + 1e-3))
    rn, st = V.restore(net, {}, iterms=False)
    assert V.worst(rn) == pytest.approx(V.worst(net))  # vias only: the pin link is left where PSM put it
    rn, st = V.restore(net, {}, iterms=True)
    assert st["iterm_moved"] == 1 and st["nodes_added"] == 1
    assert V.worst(rn) == pytest.approx(1e-3 * (3.0 + 1e-4 + 1e-3))
