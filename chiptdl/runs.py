"""Where Die Studio's run folders live, and a check that every run chip-tdl has data for still resolves.

The indexes under data/ record absolute paths as they were when built (~/die-studio/runs/<root>/...). `resolve` maps
such a path to the current location of its root, read from `runs.json` at the repo root:

    {"github": {"path": "~/die-studio/runs/github"}, "farmshare": {"path": "~/die-studio/runs/farmshare"}}

A root may name an ssh host ({"path": "/scratch/...", "host": "farmshare"}). Files on such a root are read on that
host (rebuild labels there); the check below tests them over ssh. An environment variable CHIPTDL_RUNS_<ROOT>
(e.g. CHIPTDL_RUNS_GITHUB) overrides the path on one machine, such as FarmShare itself.

    .venv/bin/python -m chiptdl.runs check     # every run name in data/ is indexed, and its DEF, SPEF and
                                               # die_extract instance_power exist; exit 1 otherwise
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "runs.json"
_REC = re.compile(r"^.*?/die-studio/runs/(github|farmshare)/(.*)$")
INDEXES = ("data/index.json", "data/macro_index.json", "data/v2/index.json")
NAMED = {"data/pdn": "{}.npz", "data/pdn_cx": "{}_k*.npz", "data/pdn_base": "{}_k*.npz", "data/complexes": "{}.json"}


def roots() -> dict:
    cfg = json.loads(CONFIG.read_text()) if CONFIG.exists() else {}
    out = {}
    for name in ("github", "farmshare"):
        c = dict(cfg.get(name, {}))
        c.setdefault("path", f"~/die-studio/runs/{name}")
        env = os.environ.get(f"CHIPTDL_RUNS_{name.upper()}")
        if env:
            c = {"path": env}
        c["path"] = os.path.expanduser(c["path"]) if not c.get("host") else c["path"]
        out[name] = c
    return out


def root(name: str) -> Path:
    return Path(roots()[name]["path"])


def resolve(path: str | os.PathLike) -> str:
    """A recorded run path, rewritten to its root's current location. Paths outside a known root are unchanged."""
    m = _REC.match(str(path))
    if not m:
        return str(path)
    return str(Path(roots()[m.group(1)]["path"]) / m.group(2))


def _host(path: str) -> str | None:
    m = _REC.match(path)
    return roots()[m.group(1)].get("host") if m else None


def _expected(r) -> list[str]:
    """Recorded paths a run needs: DEF, SPEF (if any) and, for a run with PDN labels in a full ORFS tree, die_extract's
    instance_power (runs used only by the routing tracks never had one)."""
    out = [r["def"]] + ([r["spef"]] if r.get("spef") else [])
    d = Path(r["def"])
    if (ROOT / "data/pdn" / f"{r['run']}.npz").exists() and d.parent.name != "slim" and len(d.parents) > 4:  # .../orfs/results/<plat>/<design>/base/6_final.def
        base = d.parent
        out.append(str(base.parents[3] / "reports" / base.parent.parent.name / base.parent.name / "base"
                       / "die_extract" / "instance_power.txt"))
    return out


def _missing(paths: list[str]) -> list[str]:
    """Paths (recorded form) whose resolved file does not exist; remote roots are tested in one ssh call per host."""
    by_host: dict[str | None, list[tuple[str, str]]] = {}
    for p in paths:
        by_host.setdefault(_host(p), []).append((p, resolve(p)))
    miss = []
    for host, items in by_host.items():
        if host is None or os.path.exists(items[0][1]):  # local root, or we are on the host itself
            miss += [p for p, r in items if not os.path.exists(r)]
            continue
        script = "import sys,os; [print(l) for l in sys.stdin.read().splitlines() if not os.path.exists(l)]"
        res = subprocess.run(["ssh", host, "python3 -c " + shlex.quote(script)], input="\n".join(r for _, r in items),
                             capture_output=True, text=True, check=True)
        gone = set(res.stdout.splitlines())
        miss += [p for p, r in items if r in gone]
    return miss


def check(verbose=False) -> int:
    runs = {}
    for f in INDEXES:
        fp = ROOT / f
        if not fp.exists():
            continue
        d = json.loads(fp.read_text())
        for r in d.get("runs") or d.get("units") or []:
            if r.get("def"):
                runs.setdefault(r["run"], r)
            for rp in r.get("repeats", []):
                runs.setdefault(rp["run"], {**rp, "spef": None})
    names = set()
    for d, pat in NAMED.items():
        for f in (ROOT / d).glob(pat.replace("{}", "*")):
            names.add(re.sub(r"_k\d+$", "", f.name[: -len(f.suffix)]))
    unindexed = sorted(names - set(runs))
    need = [p for r in runs.values() for p in _expected(r)]
    miss = _missing(need)
    bad_runs = sorted({run for run, r in runs.items() for p in _expected(r) if p in set(miss)})
    print(json.dumps({"roots": roots(), "indexed_runs": len(runs), "run_names_in_data": len(names),
                      "names_not_in_any_index": unindexed, "files_checked": len(need), "files_missing": len(miss),
                      "runs_with_missing_files": bad_runs if verbose else bad_runs[:20]}, indent=1))
    return 1 if unindexed or miss else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["check"])
    ap.add_argument("-v", action="store_true")
    a = ap.parse_args()
    sys.exit(check(a.v))


if __name__ == "__main__":
    main()
