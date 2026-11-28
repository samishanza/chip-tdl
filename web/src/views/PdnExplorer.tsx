import { useEffect, useMemo, useRef, useState } from "react";
import { DESIGN_LABEL, loadPdn, loadPdnIndex, MODEL_LABEL, type PdnItem } from "../data";
import { Fid, Seg, fmtNum, useTip, useWidth } from "../components/ui";
import { div, divCss, seq, seqCss } from "./color";

const LAYERS = ["met1", "met2", "met3", "met4", "met5"];
type Pdn = Awaited<ReturnType<typeof loadPdn>>;
type Mode = "pred" | "err";

/** One panel: every PDN node as a small square, coloured by value. Hover reads the nearest node. */
function NodeMap({ it, d, values, color, layer, width, onHover }: {
  it: PdnItem; d: Pdn; values: Float32Array; color: (v: number) => [number, number, number]; layer: number; width: number;
  onHover: (e: React.MouseEvent | null, i: number) => void;
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  const [x0, y0, x1, y1] = it.bbox;
  const scale = Math.min((width - 8) / (x1 - x0 || 1), (520 - 8) / (y1 - y0 || 1));
  const W = Math.round((x1 - x0) * scale + 8), H = Math.round((y1 - y0) * scale + 8);
  const dot = Math.max(1, Math.min(4, Math.round(Math.sqrt((W * H) / Math.max(1, it.n)) * 0.6)));
  const grid = useMemo(() => {  // bucket index for hover lookup
    const g = new Map<number, number[]>();
    for (let i = 0; i < it.n; i++) {
      if (layer >= 0 && d.layer[i] !== layer) continue;
      const k = Math.floor((d.x[i] - x0) * scale / 8) * 4096 + Math.floor((y1 - d.y[i]) * scale / 8);
      (g.get(k) ?? g.set(k, []).get(k)!).push(i);
    }
    return g;
  }, [d, layer, scale, it, x0, y1]);
  useEffect(() => {
    const c = ref.current!, ctx = c.getContext("2d")!;
    const img = ctx.createImageData(W, H), px = img.data;
    for (let p = 0; p < px.length; p += 4) { px[p] = 22; px[p + 1] = 27; px[p + 2] = 34; px[p + 3] = 255; }
    const order = layer >= 0 ? [layer] : [0, 1, 2, 3, 4];
    for (const L of order) for (let i = 0; i < it.n; i++) {
      if (d.layer[i] !== L) continue;
      const cx = Math.round(4 + (d.x[i] - x0) * scale), cy = Math.round(4 + (y1 - d.y[i]) * scale);
      const [r, g, b] = color(values[i]);
      for (let a = 0; a < dot; a++) for (let bb = 0; bb < dot; bb++) {
        const X = cx + a - (dot >> 1), Y = cy + bb - (dot >> 1);
        if (X < 0 || Y < 0 || X >= W || Y >= H) continue;
        const o = (Y * W + X) * 4; px[o] = r; px[o + 1] = g; px[o + 2] = b;
      }
    }
    ctx.putImageData(img, 0, 0);
  }, [W, H, values, color, layer, d, it, dot, scale, x0, y1]);
  const move = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const r = e.currentTarget.getBoundingClientRect(), mx = e.clientX - r.left - 4, my = e.clientY - r.top - 4;
    let best = -1, bd = 144;
    const gx = Math.floor(mx / 8), gy = Math.floor(my / 8);
    for (let a = -1; a <= 1; a++) for (let b = -1; b <= 1; b++) for (const i of grid.get((gx + a) * 4096 + gy + b) ?? []) {
      const dx = (d.x[i] - x0) * scale - mx, dy = (y1 - d.y[i]) * scale - my, dd = dx * dx + dy * dy;
      if (dd < bd) { bd = dd; best = i; }
    }
    onHover(best >= 0 ? e : null, best);
  };
  return <canvas ref={ref} width={W} height={H} style={{ display: "block", borderRadius: 4, border: "1px solid var(--border)", maxWidth: "100%" }}
    onMouseMove={move} onMouseLeave={() => onHover(null, -1)} />;
}

function Ramp({ css, left, right }: { css: string[]; left: string; right: string }) {
  return (
    <div style={{ display: "flex", alignItems: "center", gap: 8, fontSize: 12, color: "var(--muted)" }}>
      <span>{left}</span><span style={{ width: 160, height: 10, borderRadius: 2, background: `linear-gradient(90deg, ${css.join(",")})` }} /><span>{right}</span>
    </div>
  );
}

export function PdnExplorer() {
  const [items, setItems] = useState<PdnItem[]>([]);
  const [set, setSet] = useState("cim16x4/unseen_design");
  const [run, setRun] = useState("");
  const [k, setK] = useState(0);
  const [model, setModel] = useState("cell");
  const [mode, setMode] = useState<Mode>("pred");
  const [layer, setLayer] = useState(0);
  const [d, setD] = useState<Pdn | null>(null);
  const [err, setErr] = useState("");
  const [wrap, W] = useWidth<HTMLDivElement>();
  const tip = useTip();
  useEffect(() => { loadPdnIndex().then((x) => setItems(x.items)).catch((e) => setErr(String(e))); }, []);
  const sets = [...new Set(items.map((i) => i.set))];
  const runs = [...new Set(items.filter((i) => i.set === set).map((i) => i.run))];
  const ks = items.filter((i) => i.set === set && i.run === (run || runs[0])).map((i) => i.k);
  const it = items.find((i) => i.set === set && i.run === (run || runs[0]) && i.k === k) ?? items.find((i) => i.set === set && i.run === (run || runs[0]));
  useEffect(() => { if (it) { setD(null); loadPdn(it).then(setD).catch((e) => setErr(String(e))); } }, [it?.key]);
  const errVals = useMemo(() => (d ? Float32Array.from(d.preds[model], (v, i) => v - d.truth[i]) : null), [d, model]);
  const stats = useMemo(() => {
    if (!d || !it) return null;
    const p = d.preds[model];
    let s = 0, n = 0, pm = 0, clipped = 0;
    const top = it.drop_hi_uV * 0.9999;
    for (let i = 0; i < it.n; i++) {
      if (layer >= 0 && d.layer[i] !== layer) continue;
      s += Math.abs(p[i] - d.truth[i]); n++; pm = Math.max(pm, p[i]); if (p[i] >= top) clipped++;
    }
    return { mae: (s / Math.max(1, n) / it.worst_uV) * 100, predWorst: pm, n, clipped };
  }, [d, it, model, layer]);
  if (err) return <p>Could not load PDN data: {err}. Run <code>npm run data</code> first.</p>;
  if (!it) return <p className="lede">Loading…</p>;
  const worst = it.worst_uV;
  const seqC = (v: number) => seq(v / worst), divC = (v: number) => div(v / (0.5 * worst));
  const panelW = W >= 900 ? Math.floor((W - 16) / 2) - 4 : W - 4;
  const hover = (e: React.MouseEvent | null, i: number) => {
    if (!e || i < 0 || !d) return tip.hide();
    tip.show(e, <>node {i} · {LAYERS[d.layer[i]]} · ({d.x[i].toFixed(1)}, {d.y[i].toFixed(1)}) µm<br />
      true drop {fmtNum(d.truth[i])} µV<br />{MODEL_LABEL[model]} {fmtNum(d.preds[model][i])} µV (error {fmtNum(d.preds[model][i] - d.truth[i])})</>);
  };
  return (
    <>
      <p className="lede">Static IR drop on the VDD grid. Left: the exact solve of the extracted resistor network (checked against OpenROAD PSM). Right: what a model
        predicts for a layout it never saw in training. Synthetic cutouts (k) delete met1–met3 inside k random squares and re-solve, adding holes.</p>
      <div className="row">
        <label className="label">Design <select value={set} onChange={(e) => { setSet(e.target.value); setRun(""); setK(0); }}>
          {sets.map((s) => <option key={s} value={s}>{DESIGN_LABEL(s)}</option>)}</select></label>
        {runs.length > 1 && <label className="label">Layout <select value={run || runs[0]} onChange={(e) => setRun(e.target.value)}>
          {runs.map((r) => <option key={r}>{r}</option>)}</select></label>}
        <Seg label="Cutouts k" value={it.k} options={ks.map((v) => ({ v, l: String(v) }))} onChange={setK} />
        <Seg label="Layer" value={layer} options={[{ v: -1, l: "all" }, ...LAYERS.map((l, i) => ({ v: i, l }))]} onChange={setLayer} />
      </div>
      <div className="row">
        <label className="label">Model <select value={model} onChange={(e) => setModel(e.target.value)}>
          {it.models.map((m) => <option key={m} value={m}>{MODEL_LABEL[m]}</option>)}</select></label>
        <Seg value={mode} options={[{ v: "pred", l: "prediction" }, { v: "err", l: "error" }]} onChange={setMode} />
      </div>
      <div className="grid" style={{ gridTemplateColumns: "repeat(auto-fill, minmax(170px, 1fr))", marginBottom: 12 }}>
        <div className="card"><div className="label">Nodes · faces · b1</div><div style={{ color: "var(--ink)", fontSize: 18 }}>{it.n.toLocaleString()} · {it.faces.toLocaleString()} · {it.b1}</div></div>
        <div className="card"><div className="label">Worst true drop <Fid /></div><div style={{ color: "var(--ink)", fontSize: 18 }}>{fmtNum(worst)} µV</div></div>
        <div className="card"><div className="label">Model worst drop <Fid kind="predicted" /></div><div style={{ color: "var(--ink)", fontSize: 18 }}>{stats ? `${stats.clipped ? "≥ " : ""}${fmtNum(stats.predWorst)} µV` : "…"}</div>
          {stats && stats.clipped > 0 && <div className="label">{stats.clipped.toLocaleString()} nodes above the 4× display clip</div>}</div>
        <div className="card"><div className="label">Drop MAE, % of worst <Fid kind="predicted" /></div><div style={{ color: "var(--ink)", fontSize: 18 }}>{stats ? `${stats.clipped ? "≥ " : ""}${fmtNum(stats.mae)}%` : "…"}</div>
          <div className="label">seed 0, {layer >= 0 ? LAYERS[layer] : "all layers"}</div></div>
      </div>
      <div ref={wrap} style={{ display: "flex", gap: 16, flexWrap: "wrap" }}>
        {d ? <>
          <div><div className="label" style={{ marginBottom: 4 }}>Exact solve <Fid /></div>
            <NodeMap it={it} d={d} values={d.truth} color={seqC} layer={layer} width={panelW} onHover={hover} /></div>
          <div><div className="label" style={{ marginBottom: 4 }}>{MODEL_LABEL[model]}: {mode === "pred" ? "prediction" : "prediction − truth"} <Fid kind="predicted" /></div>
            <NodeMap it={it} d={d} values={mode === "pred" ? d.preds[model] : errVals!} color={mode === "pred" ? seqC : divC} layer={layer} width={panelW} onHover={hover} /></div>
        </> : <p className="lede">Loading {it.n.toLocaleString()} nodes…</p>}
      </div>
      <div className="row" style={{ marginTop: 10, gap: 24 }}>
        <Ramp css={seqCss} left="0 µV" right={`${fmtNum(worst)} µV (worst true drop; higher saturates)`} />
        {mode === "err" && <Ramp css={divCss} left={`−${fmtNum(worst / 2)}`} right={`+${fmtNum(worst / 2)} µV`} />}
      </div>
      <p className="label">Predictions are stored at 16-bit precision on [0, 4 × worst true drop]; values above that saturate. Interval estimates over 5 seeds are on the Track P page.</p>
      {tip.el}
    </>
  );
}
