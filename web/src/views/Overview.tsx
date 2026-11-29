import type { Summary } from "../data";
import { StatusTag, fmtNum } from "../components/ui";

const TRACK: Record<string, string> = {
  A: "Track A: per-net post-route parasitics (wirelength, R, total C, coupling C)",
  P: "Track P: power-delivery network (static IR drop and branch currents)",
  P2: "Track P2: physics base + learned residual (Amendment 3)",
};

export function Overview({ s, go }: { s: Summary; go: (v: string) => void }) {
  const n = (st: string) => s.hypotheses.filter((h) => h.status === st).length;
  const nRuns = s.labels.length;
  const p2 = s.track_p2?.sets["ws16x16/unseen_design|k0"].models;
  return (
    <>
      <p className="lede">Does topological deep learning on cell complexes of a chip layout predict what an EDA flow measures better than graph models
        given the same information? Labels come from Die Studio's OpenROAD runs on SKY130. Every hypothesis was pre-registered with a kill rule before training.</p>
      <div className="grid" style={{ marginBottom: 20 }}>
        <div className="card"><div className="label">Hypotheses killed</div><div style={{ fontSize: 30, color: "var(--ink)" }}>{n("killed")}</div>
          <div className="label">of {s.hypotheses.length} registered · {n("supported")} supported · {n("untested")} not tested · {n("pending")} pending</div></div>
        <div className="card"><div className="label">PDN label runs</div><div style={{ fontSize: 30, color: "var(--ink)" }}>{nRuns}</div>
          <div className="label">worst drop within a median 1.3% of OpenROAD PSM</div></div>
        <div className="card"><div className="label">Residual vs physics base, ws16x16 <span className="label">(predicted)</span></div><div style={{ fontSize: 30, color: "var(--ink)" }}>{p2 ? `${fmtNum(p2.cell.cur_nmae_pct[0])}% vs ${fmtNum(p2.strap_base.cur_nmae_pct[0])}%` : "…"}</div>
          <div className="label">branch-current MAE, cell complex + residual vs strap-level solve</div></div>
      </div>
      <p>The short answer: <b>topology on its own does not win; topology on top of physics does.</b> On per-net parasitics, a gradient-boosted tree on hand features transfers best,
        and every Track A hypothesis was killed. On the power grid, pure learning was worse than predicting zero on the large arrays (Track P). Once the models learn only the residual
        on a cheap strap-level solve (Track P2), they cut held-out branch-current error about 3×, and the cell complex beats a matched node model and its own scramble on every
        held-out design. About half of that face gain survives the scramble, so part of it comes from the architecture, not the topology, and on real macro designs the face gain shrinks as macros cut holes in the grid, the opposite of what was predicted. No learned model beats the exact solver on time.</p>
      {["A", "P", "P2"].map((t) => (
        <div key={t}>
          <h3>{TRACK[t]}</h3>
          <table style={{ width: "100%" }}>
            <thead><tr><th style={{ width: 70 }}>ID</th><th style={{ width: 110 }}>Status</th><th>Claim</th><th>Evidence</th></tr></thead>
            <tbody>{s.hypotheses.filter((h) => h.track === t).map((h) => (
              <tr key={h.id}><td><b>{h.id}</b></td><td><StatusTag s={h.status} /></td><td>{h.claim}</td>
                <td style={{ color: "var(--muted)" }}>{h.evidence}{h.note && <span className="label"> · docs/research/{h.note}</span>}</td></tr>))}</tbody>
          </table>
        </div>
      ))}
      <h3>Explore</h3>
      <div className="row">
        <button className="seg-btn" onClick={() => go("pdn")}>PDN explorer →</button>
        <button className="seg-btn" onClick={() => go("trackp2")}>Track P2 results →</button>
        <button className="seg-btn" onClick={() => go("trackp")}>Track P results →</button>
        <button className="seg-btn" onClick={() => go("tracka")}>Track A results →</button>
      </div>
    </>
  );
}
