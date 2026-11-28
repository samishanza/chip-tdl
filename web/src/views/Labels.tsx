import { type Summary } from "../data";
import { Fid, fmtNum, useTip, useWidth } from "../components/ui";

export function Labels({ s }: { s: Summary }) {
  const [ref, W] = useWidth<HTMLDivElement>();
  const tip = useTip();
  const L = s.labels.filter((r) => r.psm_worst_uV);
  const H = 320, l = 52, r = 16, t = 12, b = 36;
  const lo = Math.log10(Math.min(...L.flatMap((x) => [x.worst_uV, x.psm_worst_uV])) * 0.8), hi = Math.log10(Math.max(...L.flatMap((x) => [x.worst_uV, x.psm_worst_uV])) * 1.25);
  const sx = (v: number) => l + ((Math.log10(v) - lo) / (hi - lo)) * (W - l - r), sy = (v: number) => t + (1 - (Math.log10(v) - lo) / (hi - lo)) * (H - t - b);
  const ticks = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000].filter((v) => Math.log10(v) >= lo && Math.log10(v) <= hi);
  const byDesign = [...new Set(s.labels.map((x) => x.design))].map((d) => {
    const rs = s.labels.filter((x) => x.design === d), med = (a: number[]) => [...a].sort((p, q) => p - q)[Math.floor(a.length / 2)];
    return { d, n: rs.length, nodes: med(rs.map((x) => x.nodes)), b1: med(rs.map((x) => x.b1_skeleton)), ratio: med(rs.map((x) => x.worst_ratio)), r: med(rs.map((x) => x.heatmap_r ?? NaN).filter((x) => !isNaN(x))) };
  });
  return (
    <>
      <p className="lede">The PDN labels are this project's own exact solve of each run's extracted VDD network (wires from the routed DEF, via resistances from the
        PDK's RC tables, currents from OpenSTA's per-instance power). OpenROAD's PSM is the independent check.</p>
      <div ref={ref} className="card">
        <div className="label">Worst static IR drop per run: this solve vs OpenROAD PSM <Fid /></div>
        <svg width={W} height={H}>
          {ticks.map((v) => <g key={v}><line x1={sx(v)} x2={sx(v)} y1={t} y2={H - b} stroke="var(--grid)" /><line x1={l} x2={W - r} y1={sy(v)} y2={sy(v)} stroke="var(--grid)" />
            <text x={sx(v)} y={H - b + 16} fill="var(--muted)" fontSize={11} textAnchor="middle">{v}</text><text x={l - 6} y={sy(v) + 4} fill="var(--muted)" fontSize={11} textAnchor="end">{v}</text></g>)}
          <line x1={sx(10 ** lo)} y1={sy(10 ** lo)} x2={sx(10 ** hi)} y2={sy(10 ** hi)} stroke="var(--muted)" strokeDasharray="3 3" />
          <text x={l} y={H - 4} fill="var(--muted)" fontSize={11}>PSM worst drop, µV (log) →</text>
          <text x={l + 4} y={t + 10} fill="var(--muted)" fontSize={11}>↑ this solve, µV</text>
          {L.map((x) => <g key={x.run} onMouseMove={(e) => tip.show(e, <>{x.design} · run {x.run}<br />this solve {fmtNum(x.worst_uV)} µV · PSM {fmtNum(x.psm_worst_uV)} µV · ratio {x.worst_ratio.toFixed(3)}</>)} onMouseLeave={tip.hide}>
            <circle cx={sx(x.psm_worst_uV)} cy={sy(x.worst_uV)} r={10} fill="transparent" />
            <circle cx={sx(x.psm_worst_uV)} cy={sy(x.worst_uV)} r={4} fill="var(--s1)" stroke="var(--surface)" strokeWidth={1.5} /></g>)}
        </svg>
      </div>
      <h3>By design</h3>
      <table>
        <thead><tr><th>Design</th><th>Runs</th><th>Nodes (median)</th><th>b1 of grid (median)</th><th>Worst-drop ratio to PSM</th><th>Heatmap r</th></tr></thead>
        <tbody>{byDesign.map((x) => <tr key={x.d}><td>{x.d}</td><td className="num">{x.n}</td><td className="num">{x.nodes.toLocaleString()}</td><td className="num">{x.b1.toLocaleString()}</td>
          <td className="num">{x.ratio.toFixed(3)}</td><td className="num">{isNaN(x.r) ? "—" : x.r.toFixed(3)}</td></tr>)}</tbody>
      </table>
      {tip.el}
    </>
  );
}
