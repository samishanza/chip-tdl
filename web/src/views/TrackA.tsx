import { useState } from "react";
import { DESIGN_LABEL, METRIC_LABEL, type Summary } from "../data";
import { Forest, type ForestRow } from "../components/Forest";
import { Fid, Seg, StatusTag, fmtNum } from "../components/ui";

const TARGETS = ["wl_um_mape_pct", "r_ohm_mape_pct", "c_total_ff_mape_pct", "c_coupling_ff_mape_pct"];
const TAGS: Record<string, string> = { r3_r1_shown: "per net, RUDY shown", r3_r1_hidden: "per net, RUDY hidden", r3_r2_shown: "per layer, RUDY shown", r3_r2_hidden: "per layer, RUDY hidden" };
const NAME: Record<string, string> = { tdl: "TDL (cell complex)", tdl3d: "TDL, per-layer", tdl_scr: "TDL, scrambled", tdl3d_scr: "TDL per-layer, scrambled", hgnn: "hypergraph NN",
  hgnn_pool: "hypergraph + pooled tiles", hgnn_rwse: "hypergraph + RWSE", hgnn_pool3d: "hypergraph + pooled tiles, per-layer", gcn: "GCN", gbdt: "gradient-boosted trees", mlp: "MLP", rudy: "RUDY estimate", hpwl: "HPWL estimate" };

export function TrackA({ s }: { s: Summary }) {
  const tags = Object.keys(s.track_a);
  const [tag, setTag] = useState(tags[0]);
  const [target, setTarget] = useState("c_coupling_ff_mape_pct");
  const d = s.track_a[tag];
  if (!d) return <p>No Track A results exported.</p>;
  const sets = Object.keys(d.sets);
  const gapNames = [...new Set(sets.flatMap((st) => Object.keys(d.sets[st].gaps)))];
  const models = [...new Set(sets.flatMap((st) => Object.keys(d.sets[st].models)))];
  const h = (id: string) => s.hypotheses.find((x) => x.id === id)!;
  return (
    <>
      <p className="lede">Per-net post-route parasitics from OpenRCX SPEF. Error is mean absolute percentage error per net (lower is better). Gaps are TDL − baseline, 95% paired
        hierarchical bootstrap ({d.draws} draws). Baselines are given the same information as TDL.</p>
      <div className="row">{["A-H1", "A-H2", "A-H3"].map((id) => <span key={id}><b>{id}</b> <StatusTag s={h(id).status} /></span>)}</div>
      <div className="row">
        <Seg value={tag} options={tags.map((t) => ({ v: t, l: TAGS[t] ?? t }))} onChange={setTag} />
        <label className="label">Target <select value={target} onChange={(e) => setTarget(e.target.value)}>{TARGETS.map((t) => <option key={t} value={t}>{METRIC_LABEL[t]}</option>)}</select></label>
      </div>
      <div className="grid" style={{ gridTemplateColumns: "repeat(auto-fill, minmax(340px, 1fr))" }}>
        {gapNames.map((g) => {
          const [a, b] = g.split("-");
          const rows: ForestRow[] = sets.filter((st) => d.sets[st].gaps[g]?.[target]).map((st) => {
            const v = d.sets[st].gaps[g][target];
            return { label: DESIGN_LABEL(st), sub: `${d.sets[st].units.toLocaleString()} ${d.sets[st].unit}s`, pt: v[0], lo: v[1], hi: v[2], verdict: v[3], color: "var(--s3)" };
          });
          return <div key={g} className="card"><Forest title={`${NAME[a] ?? a} − ${NAME[b] ?? b} (MAPE points)`} rows={rows} aBetter="left" /></div>;
        })}
      </div>
      <h3>{METRIC_LABEL[target]} by model <Fid kind="predicted" /></h3>
      <div style={{ overflowX: "auto" }}>
        <table>
          <thead><tr><th>Model</th>{sets.map((st) => <th key={st}>{DESIGN_LABEL(st)}</th>)}</tr></thead>
          <tbody>{models.map((m) => {
            const best = (st: string) => Math.min(...Object.values(d.sets[st].models).map((x) => x[target]?.[0] ?? Infinity));
            return <tr key={m}><td>{NAME[m] ?? m}</td>{sets.map((st) => {
              const v = d.sets[st].models[m]?.[target];
              return <td key={st} className="num" style={{ fontWeight: v && v[0] === best(st) ? 700 : 400, color: v && v[0] === best(st) ? "var(--ink)" : undefined }}>
                {v ? <>{fmtNum(v[0])} <span className="label">[{fmtNum(v[1])}, {fmtNum(v[2])}]</span></> : "—"}</td>;
            })}</tr>;
          })}</tbody>
        </table>
      </div>
      <p className="label">Bold: lowest error in the column.</p>
    </>
  );
}
