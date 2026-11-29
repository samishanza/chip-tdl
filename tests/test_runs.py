"""chiptdl.runs: recorded run paths map to the configured root; data/ resolves (skipped if data/ is absent)."""
import json
from pathlib import Path

import pytest

from chiptdl import runs

REC = "/Users/someone/die-studio/runs/github/45929574438/x/orfs/results/sky130/mac8/base/6_final.def"


def test_default_root_keeps_layout(monkeypatch, tmp_path):
    monkeypatch.setattr(runs, "CONFIG", tmp_path / "none.json")
    monkeypatch.delenv("CHIPTDL_RUNS_GITHUB", raising=False)
    assert runs.resolve(REC) == str(Path.home() / "die-studio/runs/github/45929574438/x/orfs/results/sky130/mac8/base/6_final.def")


def test_config_and_env_override(monkeypatch, tmp_path):
    cfg = tmp_path / "runs.json"
    cfg.write_text(json.dumps({"github": {"path": "/scratch/runs/github", "host": "farmshare"}}))
    monkeypatch.setattr(runs, "CONFIG", cfg)
    monkeypatch.delenv("CHIPTDL_RUNS_GITHUB", raising=False)
    assert runs.resolve(REC).startswith("/scratch/runs/github/45929574438/") and runs._host(REC) == "farmshare"
    monkeypatch.setenv("CHIPTDL_RUNS_GITHUB", "/local/copy")
    assert runs.resolve(REC).startswith("/local/copy/45929574438/") and runs._host(REC) is None


def test_other_paths_unchanged():
    assert runs.resolve("/elsewhere/6_final.def") == "/elsewhere/6_final.def"


def test_every_run_in_data_resolves():
    if not (runs.ROOT / "data/v2/index.json").exists():
        pytest.skip("data/ is not in git")
    assert runs.check() == 0
