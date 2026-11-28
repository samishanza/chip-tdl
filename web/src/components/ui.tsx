import { useCallback, useRef, useState, type ReactNode } from "react";
import type { Status } from "../data";

const ICON: Record<Status, string> = { killed: "✕", supported: "✓", pending: "…", proposed: "○", untested: "–" };
export function StatusTag({ s }: { s: Status }) {
  const c = `var(--${s})`;
  return <span className="tag" style={{ color: c, border: `1px solid ${c}` }}>{ICON[s]} {s === "untested" ? "not tested" : s}</span>;
}

/** Every number shown is from a deterministic run (`tested`) or a model output (`predicted`). */
export function Fid({ kind = "tested" }: { kind?: "tested" | "predicted" }) {
  return <span className={`fid ${kind === "predicted" ? "pred" : ""}`}>{kind}</span>;
}

export function Seg<T extends string | number>({ value, options, onChange, label }: { value: T; options: { v: T; l: string }[]; onChange: (v: T) => void; label?: string }) {
  return (
    <span>
      {label && <span className="label" style={{ marginRight: 6 }}>{label}</span>}
      <span className="seg" role="group">
        {options.map((o) => <button key={String(o.v)} className={o.v === value ? "on" : ""} aria-pressed={o.v === value} onClick={() => onChange(o.v)}>{o.l}</button>)}
      </span>
    </span>
  );
}

export function useWidth<T extends HTMLElement>(): [(el: T | null) => void, number] {
  const [w, setW] = useState(640);
  const ro = useRef<ResizeObserver | null>(null);
  const ref = useCallback((el: T | null) => {
    ro.current?.disconnect();
    if (!el) return;
    ro.current = new ResizeObserver(([e]) => setW(Math.max(280, Math.floor(e.contentRect.width))));
    ro.current.observe(el);
  }, []);
  return [ref, w];
}

export function useTip() {
  const [tip, setTip] = useState<{ x: number; y: number; body: ReactNode } | null>(null);
  const el = tip ? <div className="tip" style={{ left: Math.min(tip.x + 14, window.innerWidth - 260), top: tip.y + 14 }}>{tip.body}</div> : null;
  return { el, show: (e: { clientX: number; clientY: number }, body: ReactNode) => setTip({ x: e.clientX, y: e.clientY, body }), hide: () => setTip(null) };
}

export function niceTicks(lo: number, hi: number, n = 5) {
  const span = hi - lo || 1, step0 = span / n, mag = 10 ** Math.floor(Math.log10(step0));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => span / s <= n) ?? mag * 10;
  const out: number[] = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(+v.toPrecision(10));
  return out;
}
export const fmtNum = (v: number) => (Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) >= 10 ? v.toFixed(1) : Math.abs(v) >= 1 ? v.toFixed(2) : v.toFixed(3));
