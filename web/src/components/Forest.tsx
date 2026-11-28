import { fmtNum, niceTicks, useTip, useWidth } from "./ui";

const VERDICT: Record<string, string> = { "A better": "var(--s3)", "B better": "var(--s2)", tie: "var(--muted)" };

export interface ForestRow { label: string; sub?: string; pt: number; lo: number; hi: number; verdict: string; color?: string }

/** Interval plot for paired gaps (A - B). Zero is the "no difference" line; the side that favours A is labelled. */
export function Forest({ rows, aBetter, title }: { rows: ForestRow[]; aBetter: "left" | "right"; title?: string }) {
  const [ref, W] = useWidth<HTMLDivElement>();
  const tip = useTip();
  const labW = Math.min(220, W * 0.38), padR = 16, rowH = 30, top = 22, H = top + rows.length * rowH + 26;
  const lo = Math.min(0, ...rows.map((r) => r.lo)), hi = Math.max(0, ...rows.map((r) => r.hi));
  const pad = (hi - lo) * 0.06 || 1, x0 = lo - pad, x1 = hi + pad;
  const sx = (v: number) => labW + ((v - x0) / (x1 - x0)) * (W - labW - padR);
  const ticks = niceTicks(x0, x1, Math.max(3, Math.floor((W - labW) / 80)));
  return (
    <div ref={ref} style={{ width: "100%" }}>
      {title && <div className="label" style={{ marginBottom: 2 }}>{title}</div>}
      <svg width={W} height={H} role="img" aria-label={title ?? "interval plot"}>
        {ticks.map((t) => <g key={t}><line x1={sx(t)} x2={sx(t)} y1={top - 4} y2={H - 22} stroke="var(--grid)" />
          <text x={sx(t)} y={H - 8} fill="var(--muted)" fontSize={11} textAnchor="middle">{fmtNum(t)}</text></g>)}
        <line x1={sx(0)} x2={sx(0)} y1={top - 8} y2={H - 22} stroke="var(--muted)" strokeDasharray="3 3" />
        <text x={sx(0) + (aBetter === "left" ? -6 : 6)} y={12} fill="var(--muted)" fontSize={11} textAnchor={aBetter === "left" ? "end" : "start"}>
          {aBetter === "left" ? "← A better" : "A better →"}</text>
        {rows.map((r, i) => {
          const y = top + i * rowH + rowH / 2, c = VERDICT[r.verdict] ?? "var(--muted)";
          return (
            <g key={i} onMouseMove={(e) => tip.show(e, <><b>{r.label}</b>{r.sub ? ` · ${r.sub}` : ""}<br />gap {fmtNum(r.pt)} [{fmtNum(r.lo)}, {fmtNum(r.hi)}] · {r.verdict}</>)} onMouseLeave={tip.hide}>
              <rect x={0} y={y - rowH / 2} width={W} height={rowH} fill="transparent" />
              <text x={0} y={y - (r.sub ? 2 : -4)} fill="var(--ink2)" fontSize={12}>{r.label}</text>
              {r.sub && <text x={0} y={y + 11} fill="var(--muted)" fontSize={11}>{r.sub}</text>}
              <line x1={sx(r.lo)} x2={sx(r.hi)} y1={y} y2={y} stroke={c} strokeWidth={2} strokeLinecap="round" />
              <circle cx={sx(r.pt)} cy={y} r={4.5} fill={c} stroke="var(--page)" strokeWidth={2} />
            </g>
          );
        })}
      </svg>
      <div className="label" style={{ display: "flex", gap: 12, flexWrap: "wrap" }}>
        {Object.entries(VERDICT).map(([k, c]) => <span key={k}><span style={{ display: "inline-block", width: 8, height: 8, borderRadius: 4, background: c, marginRight: 5 }} />
          {k === "A better" ? "A better (interval excludes 0)" : k === "B better" ? "B better (interval excludes 0)" : "tie"}</span>)}
      </div>
      {tip.el}
    </div>
  );
}
