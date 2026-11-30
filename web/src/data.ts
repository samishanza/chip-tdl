export type Status = "killed" | "supported" | "pending" | "proposed" | "untested";
export interface Hypothesis { id: string; track: string; status: Status; note: string | null; claim: string; evidence: string }
export type CI = [number, number, number];
export type Gap = [number, number, number, string];
export interface SetResult { unit: string; units: number; models: Record<string, Record<string, CI>>; gaps: Record<string, Record<string, Gap>> }
export type PageBlock =
  | { t: "h1" | "h2" | "h3" | "p"; text: string }
  | { t: "ul" | "ol"; items: string[] }
  | { t: "table"; head: string[]; rows: string[][] };
export interface Summary {
  page: { source: string; blocks: PageBlock[] };
  hypotheses: Hypothesis[];
  track_a: Record<string, { draws: number; sets: Record<string, SetResult> }>;
  track_p: { draws: number; sets: Record<string, SetResult>; "P-H2": Record<string, Record<string, { gap_by_k: number[]; spearman: number; k4_minus_k0: CI }>> };
  track_p2: { draws: number; sets: Record<string, SetResult>; infer_s: Record<string, number>; base_s: number; exact_s: number;
    macro: { draws: number; sets: Record<string, SetResult>; h3: Record<string, { gap_by_m: number[]; spearman: number; m4_minus_m0: CI }>;
      block_h3: Record<string, { gap_by_m: number[]; spearman: number; m4_minus_m0: CI }> } | null } | null;
  pcg: { design: string; free_nodes: number; exact_s: number; ilu_setup_s: number; iters: Record<string, number>;
         curves: Record<string, [number, number][]>; models: Record<string, { infer_s: number; drop_nmae_pct: number }>;
         warm: Record<string, Record<string, number>> } | null;
  labels: { run: string; design: string; nodes: number; edges: number; b0: number; b1_skeleton: number; worst_uV: number;
            psm_worst_uV: number; worst_ratio: number; heatmap_r: number | null }[];
}
export interface PdnItem { key: string; run: string; k: number; design: string; set: string; n: number; bbox: number[];
  drop_hi_uV: number; worst_uV: number; b1: number; faces: number; models: string[] }

let cache: Promise<Summary> | null = null;
export const loadSummary = () => (cache ??= fetch("data/summary.json").then((r) => { if (!r.ok) throw new Error(`summary.json: ${r.status}`); return r.json(); }));
export const loadPdnIndex = (): Promise<{ clip: number; items: PdnItem[] }> => fetch("data/pdn/index.json").then((r) => r.json());
export async function loadPdn(it: PdnItem) {
  const buf = await (await fetch(`data/pdn/${it.key}.bin`)).arrayBuffer();
  const u = new Uint16Array(buf), n = it.n;
  const col = (i: number) => u.subarray(i * n, (i + 1) * n);
  const [x0, y0, x1, y1] = it.bbox;
  const sx = (x1 - x0) / 65535, sy = (y1 - y0) / 65535, sd = it.drop_hi_uV / 65535;
  const x = Float32Array.from(col(0), (v) => x0 + v * sx), y = Float32Array.from(col(1), (v) => y0 + v * sy);
  const layer = Uint8Array.from(col(2));
  const truth = Float32Array.from(col(3), (v) => v * sd);
  const preds: Record<string, Float32Array> = {};
  it.models.forEach((m, i) => { preds[m] = Float32Array.from(col(4 + i), (v) => v * sd); });
  return { x, y, layer, truth, preds };
}

export const MODEL_COLOR: Record<string, string> = { node: "var(--s1)", node_pe: "var(--s2)", cell: "var(--s3)", cell_scr: "var(--s4)" };
export const MODEL_LABEL: Record<string, string> = { node: "node GNN", node_pe: "node GNN + encodings", cell: "cell complex", cell_scr: "cell complex, scrambled faces",
  "p2:cell": "P2: cell complex + residual", "p2:node": "P2: node GNN + residual", "p2:strap_base": "P2: strap-level solve (base)" };
export const P2_LABEL: Record<string, string> = { node: "node GNN + residual", node_pe: "node GNN + encodings + residual", cell: "cell complex + residual",
  cell_scr: "cell complex, scrambled faces + residual", strap_base: "strap-level solve alone", zero: "predict zero" };
export const METRIC_LABEL: Record<string, string> = {
  drop_nmae_pct: "Drop MAE (% of worst drop)", cur_nmae_pct: "Branch-current MAE (% of max |I|)",
  cur_top10_f1: "Top-10% branch-current F1 (EM proxy)", hot_top10_f1: "Top-10% drop-node F1 (hotspots)",
  wl_um_mape_pct: "Wirelength MAPE %", c_total_ff_mape_pct: "Total C MAPE %", c_coupling_ff_mape_pct: "Coupling C MAPE %", r_ohm_mape_pct: "R MAPE %",
};
export const higherBetter = (m: string) => m.includes("f1");
export const DESIGN_LABEL = (s: string) => s.split("/")[0] + (s.includes("in_family") ? " (in-family)" : " (unseen design)");
