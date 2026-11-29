import { useEffect, useState } from "react";
import { loadSummary, type Summary } from "./data";
import { Overview } from "./views/Overview";
import { PdnExplorer } from "./views/PdnExplorer";
import { TrackP } from "./views/TrackP";
import { TrackP2 } from "./views/TrackP2";
import { TrackA } from "./views/TrackA";
import { Labels } from "./views/Labels";

const VIEWS = [
  { id: "overview", label: "Findings" },
  { id: "pdn", label: "PDN Explorer" },
  { id: "trackp2", label: "Track P2: physics + residual" },
  { id: "trackp", label: "Track P: IR drop" },
  { id: "tracka", label: "Track A: Parasitics" },
  { id: "labels", label: "Label Quality" },
] as const;
type ViewId = (typeof VIEWS)[number]["id"];

export function App() {
  const initial = (location.hash.slice(1) as ViewId) || "overview";
  const [view, setView] = useState<ViewId>(VIEWS.some((v) => v.id === initial) ? initial : "overview");
  const [s, setS] = useState<Summary | null>(null);
  const [err, setErr] = useState("");
  useEffect(() => { loadSummary().then(setS).catch((e) => setErr(String(e))); }, []);
  useEffect(() => {
    const on = () => { const h = location.hash.slice(1) as ViewId; if (VIEWS.some((v) => v.id === h)) setView(h); };
    window.addEventListener("hashchange", on);
    return () => window.removeEventListener("hashchange", on);
  }, []);
  useEffect(() => { history.replaceState(null, "", `#${view}`); window.scrollTo(0, 0); }, [view]);
  const body = err ? <p>Could not load results: {err}. Run <code>npm run data</code> to export them.</p>
    : !s ? <p className="lede">Loading…</p>
    : view === "overview" ? <Overview s={s} go={(v) => setView(v as ViewId)} />
    : view === "pdn" ? <PdnExplorer />
    : view === "trackp2" ? <TrackP2 s={s} />
    : view === "trackp" ? <TrackP s={s} />
    : view === "tracka" ? <TrackA s={s} />
    : <Labels s={s} />;
  return (
    <div className="shell">
      <nav className="nav">
        <div className="brand">chip-tdl</div>
        <div className="sub">topology on SKY130 layouts · from Die Studio runs</div>
        {VIEWS.map((v) => <button key={v.id} className={v.id === view ? "on" : ""} onClick={() => setView(v.id)}>{v.label}</button>)}
      </nav>
      <main className="main">
        <h2>{VIEWS.find((v) => v.id === view)!.label}</h2>
        {body}
      </main>
    </div>
  );
}
