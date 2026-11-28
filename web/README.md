# chip-tdl web viewer

A static viewer for chip-tdl's findings. It uses Die Studio's frontend shell (sidebar views, dark theme, a tag on every
number) and needs no backend.

    npm install
    npm run data      # runs chiptdl.web_export: results + per-node PDN predictions into public/data/ (gitignored)
    npm run dev       # http://localhost:5173
    npm run build     # dist/, deployable as a static site

## Views

- **Findings**: every pre-registered hypothesis, its status and its evidence.
- **PDN Explorer**: the exact IR-drop solve next to each model's prediction or error, node by node, for every
  held-out layout and cutout level.
- **Track P**: P-H1 interval plots, model scores, P-H2 gap by holes, and P-H3 error-vs-time against PCG.
- **Track A**: per-net parasitic gaps and model scores, with RUDY shown or hidden.
- **Label Quality**: this project's IR-drop solve against OpenROAD PSM for all 110 runs.

## Labels on numbers

`tested` marks a deterministic number (solver, OpenROAD). `predicted` marks a model output.

## Deploy (password-protected)

Vercel project `chip-tdl-viewer`, https://chip-tdl-viewer.vercel.app. `middleware.js` (Vercel Routing Middleware) puts
HTTP Basic Auth in front of every path, data files included, and fails closed if the env is missing. The credentials
are the project's production env vars `SITE_USER` and `SITE_PASSWORD`; the password is also kept locally in
`web/.deploy-password` (gitignored, never committed). `.vercelignore` uploads `public/data/` even though git ignores it.

    npm run data && vercel deploy --prod --yes     # from web/
