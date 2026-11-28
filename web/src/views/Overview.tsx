import type { Summary } from "../data";
import { StatusTag } from "../components/ui";

const TRACK: Record<string, string> = {
  A: "Track A: per-net post-route parasitics (wirelength, R, total C, coupling C)",
  P: "Track P: power-delivery network (static IR drop and branch currents)",
  P2: "Track P2: physics base + learned residual (Amendment 3, proposed)",
};

export function Overview({ s, go }: { s: Summary; go: (v: string) => void }) {
  const n = (st: string) => s.hypotheses.filter((h) => h.status === st).length;
  const nRuns = s.labels.length;
  return (
    <>
      <p className="lede">Does topological deep learning on cell complexes of a chip layout predict what an EDA flow measures better than graph models
        given the same information? Labels come from Die Studio's OpenROAD runs on SKY130. Every hypothesis was pre-registered with a kill rule before training.</p>
      <div className="grid" style={{ marginBottom: 20 }}>
        <div className="card"><div className="label">Hypotheses killed</div><div style={{ fontSize: 30, color: "var(--ink)" }}>{n("killed")}</div>
          <div className="label">of {s.hypotheses.length} registered · {n("untested")} not tested · {n("proposed")} proposed</div></div>
        <div className="card"><div className="label">PDN label runs</div><div style={{ fontSize: 30, color: "var(--ink)" }}>{nRuns}</div>
          <div className="label">worst drop within a median 1.3% of OpenROAD PSM</div></div>
        <div className="card"><div className="label">Where faces helped</div><div style={{ fontSize: 30, color: "var(--ink)" }}>cim16x4</div>
          <div className="label">the one held-out design with real macro holes (b1 = 4)</div></div>
      </div>
      <p>The short answer so far: <b>no general win for topology.</b> On per-net parasitics, a gradient-boosted tree on hand features transfers best. On the power grid,
        the cell-complex model beats a node model with positional encodings only where the grid has real holes, and no learned model beats the sparse solver.</p>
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
        <button className="seg-btn" onClick={() => go("trackp")}>Track P results →</button>
        <button className="seg-btn" onClick={() => go("tracka")}>Track A results →</button>
      </div>
    </>
  );
}
