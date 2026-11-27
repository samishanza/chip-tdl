# chip-tdl

Topological deep learning for chip layouts: a placed design as a combinatorial complex (cells, nets as hyperedges,
layout tiles), used to predict post-route net parasitics before routing. Data: Die Studio's OpenROAD/SKY130 runs.

```
~/.local/bin/python3.11 -m venv .venv && .venv/bin/pip install numpy scipy torch pytest
git clone ~/die-studio external/die-studio        # read-only: LEF and parser cross-checks
.venv/bin/python -m chiptdl.dataset               # data/complexes/*.pkl from ~/die-studio/runs/github
.venv/bin/python -m chiptdl.train                 # data/results.json
.venv/bin/python -m pytest -q
```

Results: [net parasitics](docs/research/2026-11-27-net-parasitics-first-results.md), [3D per-layer routing](docs/research/2026-11-27-per-layer-3d.md).
Rules: [CLAUDE.md](CLAUDE.md).
