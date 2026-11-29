import { useState } from "react";
import { DESIGN_LABEL, higherBetter, METRIC_LABEL, P2_LABEL, type Summary } from "../data";
import { Forest, type ForestRow } from "../components/Forest";
import { Fid, Seg, StatusTag, fmtNum } from "../components/ui";

const METRICS = ["cur_nmae_pct", "cur_top10_f1", "drop_nmae_pct", "hot_top10_f1"];
const H1: [string, string][] = [["cell-strap_base", "cell + residual − strap-level solve"], ["node-strap_base", "node + residual − strap-level solve"],
  ["cell-zero", "cell + residual − zero"], ["node-zero", "node + residual − zero"]];
const H2: [string, string][] = [["cell-node_pe", "cell − node GNN + encodings"], ["cell-cell_scr", "cell − scrambled faces"]];
const ORDER = ["cell", "cell_scr", "node_pe", "node", "strap_base", "zero"];

export function TrackP2({ s }: { s: Summary }) {
  const [metric, setMetric] = useState("cur_nmae_pct");
  const [k, setK] = useState(0);
  const tp = s.track_p2;
  if (!tp) return <p className="lede">Track P2 results have not been exported yet.</p>;
  const hyp = (id: string) => s.hypotheses.find((h) => h.id === id)!;
  const sets = [...new Set(Object.keys(tp.sets).map((x) => x.split("|")[0]))];
  const held = sets.filter((x) => !x.includes("in_family"));
  const hb = higherBetter(metric);
  const rows = (g: string, only: string[]): ForestRow[] => only.map((st) => {
    const r = tp.sets[`${st}|k${k}`], v = r.gaps[g][metric];
    return { label: DESIGN_LABEL(st), sub: `${r.units.toLocaleString()} ${r.unit.replace("_", " ")}s`, pt: v[0], lo: v[1], hi: v[2], verdict: v[3] };
  });
  const forest = (gs: [string, string][], only: string[]) => (
    <div className="grid" style={{ gridTemplateColumns: "repeat(auto-fill, minmax(340px, 1fr))" }}>
      {gs.map(([g, t]) => <div key={g} className="card"><Forest title={`${t}: ${METRIC_LABEL[metric]}`} rows={rows(g, only)} aBetter={hb ? "right" : "left"} /></div>)}
    </div>);
  const ws = sets.filter((x) => x.startsWith("ws"));
  const best = (st: string) => { const m = tp.sets[`${st}|k${k}`].models; const v = ORDER.map((o) => m[o]?.[metric]?.[0] ?? NaN); return hb ? Math.max(...v) : Math.min(...v); };
  const inf = Object.values(tp.infer_s);
  return (
    <>
      <p className="lede">Each met1 node's current is lumped to its nearest via landing and the remaining network is solved exactly: the <b>strap-level solve</b>. The same four
        models as Track P (≈386k parameters, 5 seeds) then learn only the correction to it. Intervals are 95% paired hierarchical bootstraps ({tp.draws} draws). Gaps are <b>A − B</b>.</p>
      <div className="row">
        <label className="label">Metric <select value={metric} onChange={(e) => setMetric(e.target.value)}>{METRICS.map((m) => <option key={m} value={m}>{METRIC_LABEL[m]}</option>)}</select></label>
        <Seg label="Cutouts k" value={k} options={[0, 1, 2, 3, 4].map((v) => ({ v, l: String(v) }))} onChange={setK} />
      </div>
      <h3>P2-H1 · does the residual beat the physics base and zero at scale? <StatusTag s={hyp("P2-H1").status} /></h3>
      <p className="label">{hyp("P2-H1").evidence} The rule reads branch-current MAE at k = 0 on the two ws arrays.</p>
      {forest(H1, ws)}
      <h3>P2-H2 · do faces help the residual? <StatusTag s={hyp("P2-H2").status} /></h3>
      <p className="label">{hyp("P2-H2").evidence} The rule is P-H1's: cell beats node + encodings on current MAE and F1, and beats its own scramble, on every held-out design (k = 0).</p>
      {forest(H2, held)}
      <h3>Model scores at k = {k} <Fid kind="predicted" /></h3>
      <p className="label">Bold marks the best value per design. The strap-level solve and zero are fixed predictions, so their intervals come from blocks or layouts only.</p>
      <div style={{ overflowX: "auto" }}>
        <table>
          <thead><tr><th>Design</th>{ORDER.map((m) => <th key={m}>{P2_LABEL[m]}</th>)}</tr></thead>
          <tbody>{sets.map((st) => <tr key={st}><td>{DESIGN_LABEL(st)}</td>{ORDER.map((m) => {
            const v = tp.sets[`${st}|k${k}`].models[m]?.[metric];
            if (!v) return <td key={m}>–</td>;
            return <td key={m} className="num">{v[0] === best(st) ? <b>{fmtNum(v[0])}</b> : fmtNum(v[0])} <span className="label">[{fmtNum(v[1])}, {fmtNum(v[2])}]</span></td>;
          })}</tr>)}</tbody>
        </table>
      </div>
      <h3>P2-H3 · real macro holes <StatusTag s={hyp("P2-H3").status} /></h3>
      <p className="label">{hyp("P2-H3").evidence} Supported would need the gap to fall with macro count (ρ ≤ −0.8 and a 4-vs-0 interval below 0).</p>
      {tp.macro && (() => {
        const mm = tp.macro, h = mm.h3[metric], counts = [0, 1, 2, 4];
        return <>
          <div className="card"><Forest title={`cell − node GNN + encodings by macro count: ${METRIC_LABEL[metric]}`} aBetter={hb ? "right" : "left"}
            rows={counts.map((c) => { const r = mm.sets[`macro/m${c}`], v = r.gaps["cell-node_pe"][metric];
              return { label: `${c} macro${c === 1 ? "" : "s"}`, sub: `${r.units} layouts`, pt: v[0], lo: v[1], hi: v[2], verdict: v[3] }; })} /></div>
          <p className="label">Spearman ρ over macro count {h.spearman.toFixed(1)}; gap at 4 macros − gap at 0: {fmtNum(h.m4_minus_m0[0])} [{fmtNum(h.m4_minus_m0[1])}, {fmtNum(h.m4_minus_m0[2])}].
            The three 0-macro layouts are identical, so that row carries seed variance only. With 20 µm blocks as units: {fmtNum(mm.block_h3[metric].m4_minus_m0[0])} [{fmtNum(mm.block_h3[metric].m4_minus_m0[1])}, {fmtNum(mm.block_h3[metric].m4_minus_m0[2])}].</p>
        </>;
      })()}
      <h3>Time on ws16x16 <Fid /></h3>
      <div className="grid" style={{ gridTemplateColumns: "repeat(auto-fill, minmax(170px, 1fr))" }}>
        <div className="card"><div className="label">Exact sparse solve</div><div style={{ color: "var(--ink)", fontSize: 18 }}>{tp.exact_s.toFixed(2)} s</div></div>
        <div className="card"><div className="label">Strap-level solve</div><div style={{ color: "var(--ink)", fontSize: 18 }}>{tp.base_s.toFixed(2)} s</div></div>
        <div className="card"><div className="label">Residual forward pass</div><div style={{ color: "var(--ink)", fontSize: 18 }}>{Math.min(...inf).toFixed(1)}–{Math.max(...inf).toFixed(1)} s</div>
          <div className="label">median of 5 seeds, by model</div></div>
      </div>
      <p className="label">No speed claim: base + residual takes longer than the exact answer. The result is about accuracy from a cheap base plus a learned correction.
        Caveats: one layout per held-out design, and the ws arrays were already seen in Track P (disclosed in Amendment 3).</p>
    </>
  );
}
