import { useState } from "react";
import { DESIGN_LABEL, higherBetter, METRIC_LABEL, MODEL_COLOR, MODEL_LABEL, type Summary } from "../data";
import { Forest, type ForestRow } from "../components/Forest";
import { Fid, Seg, StatusTag, fmtNum, niceTicks, useTip, useWidth } from "../components/ui";

const METRICS = ["cur_nmae_pct", "cur_top10_f1", "drop_nmae_pct", "hot_top10_f1"];
const TP_MODELS = ["node", "node_pe", "cell", "cell_scr"];  // Track P models only (MODEL_LABEL also names P2's)
const GAPS: [string, string][] = [["cell-node_pe", "vs node GNN + encodings"], ["cell-cell_scr", "vs scrambled faces"], ["cell-node", "vs node GNN"]];

function GapByK({ pts, title, rho }: { pts: number[]; title: string; rho: number }) {
  const [ref, W0] = useWidth<HTMLDivElement>();
  const tip = useTip();
  const W = W0, H = 150, l = 44, r = 10, t = 10, b = 26;
  const lo = Math.min(0, ...pts), hi = Math.max(0, ...pts), pad = (hi - lo) * 0.1 || 1;
  const sy = (v: number) => t + (1 - (v - (lo - pad)) / (hi - lo + 2 * pad)) * (H - t - b), sx = (k: number) => l + (k / 4) * (W - l - r);
  return (
    <div ref={ref} className="card" style={{ padding: 10 }}>
      <div style={{ display: "flex", justifyContent: "space-between" }}><span style={{ color: "var(--ink)" }}>{title}</span><span className="label">Spearman ρ {rho.toFixed(1)}</span></div>
      <svg width={W} height={H}>
        {niceTicks(lo - pad, hi + pad, 4).map((v) => <g key={v}><line x1={l} x2={W - r} y1={sy(v)} y2={sy(v)} stroke="var(--grid)" />
          <text x={l - 6} y={sy(v) + 4} fill="var(--muted)" fontSize={11} textAnchor="end">{fmtNum(v)}</text></g>)}
        <line x1={l} x2={W - r} y1={sy(0)} y2={sy(0)} stroke="var(--muted)" strokeDasharray="3 3" />
        {pts.map((_, k) => <text key={k} x={sx(k)} y={H - 8} fill="var(--muted)" fontSize={11} textAnchor="middle">k={k}</text>)}
        <polyline points={pts.map((v, k) => `${sx(k)},${sy(v)}`).join(" ")} fill="none" stroke="var(--s3)" strokeWidth={2} />
        {pts.map((v, k) => <g key={k} onMouseMove={(e) => tip.show(e, <>k = {k} cutouts · gap {fmtNum(v)}</>)} onMouseLeave={tip.hide}>
          <circle cx={sx(k)} cy={sy(v)} r={12} fill="transparent" /><circle cx={sx(k)} cy={sy(v)} r={4} fill="var(--s3)" stroke="var(--surface)" strokeWidth={2} /></g>)}
      </svg>
      {tip.el}
    </div>
  );
}

function PcgChart({ s }: { s: NonNullable<Summary["pcg"]> }) {
  const [ref, W] = useWidth<HTMLDivElement>();
  const tip = useTip();
  const H = 300, l = 52, r = 16, t = 14, b = 36;
  const tmin = 1e-3, tmax = 10, emin = 1e-9, emax = 1e3;
  const sx = (v: number) => l + ((Math.log10(Math.max(v, tmin)) - Math.log10(tmin)) / (Math.log10(tmax) - Math.log10(tmin))) * (W - l - r);
  const sy = (v: number) => t + (1 - (Math.log10(Math.max(v, emin)) - Math.log10(emin)) / (Math.log10(emax) - Math.log10(emin))) * (H - t - b);
  const lines: [string, string, string][] = [["jacobi", "PCG, Jacobi", "var(--s1)"], ["ilu", "PCG, ILU (incl. setup)", "var(--s2)"]];
  return (
    <div ref={ref}>
      <svg width={W} height={H} role="img" aria-label="solver error versus wall time">
        {[1e-3, 1e-2, 1e-1, 1, 10].map((v) => <g key={v}><line x1={sx(v)} x2={sx(v)} y1={t} y2={H - b} stroke="var(--grid)" />
          <text x={sx(v)} y={H - b + 16} fill="var(--muted)" fontSize={11} textAnchor="middle">{v >= 1 ? `${v} s` : `${v * 1000} ms`}</text></g>)}
        {[1e-9, 1e-6, 1e-3, 1, 1e3].map((v) => <g key={v}><line x1={l} x2={W - r} y1={sy(v)} y2={sy(v)} stroke="var(--grid)" />
          <text x={l - 6} y={sy(v) + 4} fill="var(--muted)" fontSize={11} textAnchor="end">{v >= 1 ? `${v}%` : `1e${Math.log10(v)}%`}</text></g>)}
        <text x={l} y={H - 4} fill="var(--muted)" fontSize={11}>wall time (log) →</text>
        <line x1={sx(s.exact_s)} x2={sx(s.exact_s)} y1={t} y2={H - b} stroke="var(--ink2)" strokeDasharray="4 3" />
        <text x={sx(s.exact_s) + 4} y={t + 10} fill="var(--ink2)" fontSize={11}>exact solve {s.exact_s.toFixed(2)} s</text>
        {lines.map(([k, , c]) => <polyline key={k} fill="none" stroke={c} strokeWidth={2}
          points={s.curves[k].map(([tt, e]) => `${sx(tt)},${sy(e)}`).join(" ")} />)}
        {Object.entries(s.models).map(([m, p]) => <g key={m} onMouseMove={(e) => tip.show(e, <>{MODEL_LABEL[m]}: {p.infer_s.toFixed(2)} s, drop MAE {fmtNum(p.drop_nmae_pct)}% of worst</>)} onMouseLeave={tip.hide}>
          <circle cx={sx(p.infer_s)} cy={sy(p.drop_nmae_pct)} r={12} fill="transparent" />
          <circle cx={sx(p.infer_s)} cy={sy(p.drop_nmae_pct)} r={5} fill={MODEL_COLOR[m]} stroke="var(--page)" strokeWidth={2} /></g>)}
      </svg>
      <div className="row" style={{ fontSize: 12 }}>
        {lines.map(([k, l2, c]) => <span key={k}><span style={{ display: "inline-block", width: 14, height: 2, background: c, verticalAlign: "middle", marginRight: 6 }} />{l2}: {s.iters[k]} iterations to 1e-8</span>)}
        {Object.keys(s.models).map((m) => <span key={m}><span style={{ display: "inline-block", width: 8, height: 8, borderRadius: 4, background: MODEL_COLOR[m], marginRight: 6 }} />{MODEL_LABEL[m]}</span>)}
      </div>
      {tip.el}
    </div>
  );
}

export function TrackP({ s }: { s: Summary }) {
  const [metric, setMetric] = useState("cur_nmae_pct");
  const [k, setK] = useState(0);
  const tp = s.track_p, sets = [...new Set(Object.keys(tp.sets).map((x) => x.split("|")[0]))];
  const hb = higherBetter(metric);
  const hyp = (id: string) => s.hypotheses.find((h) => h.id === id)!;
  const rows = (g: string): ForestRow[] => sets.map((st) => {
    const v = tp.sets[`${st}|k${k}`].gaps[g][metric];
    return { label: DESIGN_LABEL(st), sub: `${tp.sets[`${st}|k${k}`].units} ${tp.sets[`${st}|k${k}`].unit.replace("_", " ")}s`, pt: v[0], lo: v[1], hi: v[2], verdict: v[3], color: "var(--s3)" };
  });
  return (
    <>
      <p className="lede">Four models with matched parameter counts (≈386k), 5 seeds each, predict node drops; branch currents follow by Ohm's law. Intervals are 95% paired
        hierarchical bootstraps ({tp.draws} draws: seeds, then layouts or 20 µm blocks). Gaps are <b>cell − other</b>.</p>
      <div className="row">
        <label className="label">Metric <select value={metric} onChange={(e) => setMetric(e.target.value)}>{METRICS.map((m) => <option key={m} value={m}>{METRIC_LABEL[m]}</option>)}</select></label>
        <Seg label="Cutouts k" value={k} options={[0, 1, 2, 3, 4].map((v) => ({ v, l: String(v) }))} onChange={setK} />
      </div>
      <h3>P-H1 · faces vs matched node models <StatusTag s={hyp("P-H1").status} /></h3>
      <p className="label">{hyp("P-H1").evidence}</p>
      <div className="grid" style={{ gridTemplateColumns: "repeat(auto-fill, minmax(340px, 1fr))" }}>
        {GAPS.map(([g, t]) => <div key={g} className="card"><Forest title={`cell ${t}: ${METRIC_LABEL[metric]}`} rows={rows(g)} aBetter={hb ? "right" : "left"} /></div>)}
      </div>
      <h3>Model scores at k = {k} <Fid kind="predicted" /></h3>
      <div style={{ overflowX: "auto" }}>
        <table>
          <thead><tr><th>Design</th>{TP_MODELS.map((m) => <th key={m}>{MODEL_LABEL[m]}</th>)}</tr></thead>
          <tbody>{sets.map((st) => <tr key={st}><td>{DESIGN_LABEL(st)}</td>{TP_MODELS.map((m) => {
            const v = tp.sets[`${st}|k${k}`].models[m][metric];
            return <td key={m} className="num">{fmtNum(v[0])} <span className="label">[{fmtNum(v[1])}, {fmtNum(v[2])}]</span></td>;
          })}</tr>)}</tbody>
        </table>
      </div>
      <h3>P-H2 · does the gain grow with holes? <StatusTag s={hyp("P-H2").status} /></h3>
      <p className="label">cell − node GNN + encodings, {METRIC_LABEL[metric]}, by number of synthetic cutouts. Supported would need a falling line (ρ ≤ −0.8) for error metrics. Each panel has its own scale.</p>
      <div className="grid">
        {sets.map((st) => { const v = tp["P-H2"][st][metric]; return <GapByK key={st} title={DESIGN_LABEL(st)} pts={v.gap_by_k} rho={v.spearman} />; })}
      </div>
      {s.pcg && <>
        <h3>P-H3 · learning vs the solver on {s.pcg.design} ({s.pcg.free_nodes.toLocaleString()} free nodes) <StatusTag s={hyp("P-H3").status} /></h3>
        <p className="label">Drop error (% of worst drop) against wall time. Solver curves are iterates of preconditioned conjugate gradients; dots are one forward pass of each model (median of 5 seeds).
          Warm-starting Jacobi PCG from a model's prediction took {Math.min(...Object.values(s.pcg.warm.jacobi))}–{Math.max(...Object.values(s.pcg.warm.jacobi))} iterations against {s.pcg.iters.jacobi} from zero.</p>
        <div className="card"><PcgChart s={s.pcg} /></div>
      </>}
    </>
  );
}
