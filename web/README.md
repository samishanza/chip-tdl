# chip-tdl web viewer

A static viewer for chip-tdl's findings. It uses Die Studio's frontend shell (sidebar views, dark theme, a tag on every
number) and needs no backend.

    npm install
    npm run data      # runs chiptdl.web_export: results + per-node PDN predictions into public/data/ (gitignored)
    npm run dev       # http://localhost:5173
    npm run build     # dist/, deployable as a static site

## Views

- **Findings**: the freeze summary, `docs/research/2026-11-30-summary.md`, rendered verbatim (every hypothesis, key numbers, limitations, pending items).
- **PDN Explorer**: the exact IR-drop solve next to each model's prediction or error, node by node, for every
  held-out layout and cutout level.
- **Track P**: P-H1 interval plots, model scores, P-H2 gap by holes, and P-H3 error-vs-time against PCG.
- **Track A**: per-net parasitic gaps and model scores, with RUDY shown or hidden.
- **Label Quality**: this project's IR-drop solve against OpenROAD PSM for all 110 runs.

## Labels on numbers

`tested` marks a deterministic number (solver, OpenROAD). `predicted` marks a model output.

## Deploy (public)

Vercel project `chip-tdl-viewer`, https://chip-tdl-viewer.vercel.app, public (no password; the Basic Auth middleware
was removed 2026-11-28 at the user's request). `.vercelignore` uploads `public/data/` even though git ignores it.

    npm run data && vercel deploy --prod --yes     # from web/
