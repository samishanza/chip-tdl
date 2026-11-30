import type { ReactNode } from "react";
import type { PageBlock, Summary } from "../data";

// The Findings view is the freeze summary note (docs/research/2026-11-30-summary.md), rendered from the blocks
// chiptdl.web_export parses out of it, text unchanged. Inline markup: **bold** and `code`.
function inline(text: string): ReactNode[] {
  return text.split(/(\*\*[^*]+\*\*|`[^`]+`)/g).filter(Boolean).map((part, i) =>
    part.startsWith("**") ? <b key={i}>{part.slice(2, -2)}</b>
      : part.startsWith("`") ? <code key={i}>{part.slice(1, -1)}</code>
      : <span key={i}>{part}</span>);
}

// Same colour tokens as StatusTag (--supported, --killed, --pending, --untested); the status text is shown as written.
const STATUS_COLOR: [RegExp, string][] = [[/^supported/, "var(--supported)"], [/^killed/, "var(--killed)"],
  [/^pending/, "var(--pending)"], [/^not tested/, "var(--untested)"]];

function cell(text: string, col: string) {
  if (col !== "status") return inline(text);
  const c = STATUS_COLOR.find(([re]) => re.test(text))?.[1];
  return <span style={{ color: c ?? "var(--muted)", fontWeight: 600 }}>{text}</span>;
}

function Block({ b }: { b: PageBlock }) {
  switch (b.t) {
    case "h1": return <p className="lede"><b>{inline(b.text)}</b></p>;
    case "h2": return <h3>{inline(b.text)}</h3>;
    case "h3": return <h4>{inline(b.text)}</h4>;
    case "p": return <p>{inline(b.text)}</p>;
    case "ul": return <ul>{b.items.map((x, i) => <li key={i}>{inline(x)}</li>)}</ul>;
    case "ol": return <ol>{b.items.map((x, i) => <li key={i}>{inline(x)}</li>)}</ol>;
    case "table": return (
      <div style={{ overflowX: "auto" }}>
        <table style={{ width: "100%" }}>
          <thead><tr>{b.head.map((h) => <th key={h}>{h}</th>)}</tr></thead>
          <tbody>{b.rows.map((r, i) => <tr key={i}>{r.map((c, j) => <td key={j}>{cell(c, b.head[j])}</td>)}</tr>)}</tbody>
        </table>
      </div>);
  }
}

export function Overview({ s, go }: { s: Summary; go: (v: string) => void }) {
  return (
    <>
      {s.page.blocks.map((b, i) => <Block key={i} b={b} />)}
      <p className="label">Source: {s.page.source}</p>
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
