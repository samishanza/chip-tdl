// Sequential (dark surface): one hue, dark -> light, from the reference blue ramp (550 -> 100); 550 keeps zero-drop nodes visible on the surface.
const SEQ = ["#1c5cab", "#256abf", "#2a78d6", "#3987e5", "#5598e7", "#6da7ec", "#86b6ef", "#9ec5f4", "#b7d3f6", "#cde2fb"];
// Diverging: blue (prediction below truth) <-> gray midpoint <-> red (above).
const DIV = ["#2a78d6", "#3987e5", "#5d84b5", "#383835", "#a85a58", "#e66767", "#e34948"];
const rgb = (h: string) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));
const S = SEQ.map(rgb), D = DIV.map(rgb);
function lerp(stops: number[][], t: number): [number, number, number] {
  t = Math.min(1, Math.max(0, t)) * (stops.length - 1);
  const i = Math.min(stops.length - 2, Math.floor(t)), f = t - i;
  return [0, 1, 2].map((c) => Math.round(stops[i][c] + (stops[i + 1][c] - stops[i][c]) * f)) as [number, number, number];
}
export const seq = (t: number) => lerp(S, t);
export const div = (t: number) => lerp(D, (t + 1) / 2);  // t in [-1, 1]
export const seqCss = SEQ, divCss = DIV;
