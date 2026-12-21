"""
Run a comparison specification of papers/stochocc/specs, one task at a time.

    python -m papers.stochocc.run SPEC.json --list
    python -m papers.stochocc.run SPEC.json --task I --root DIR [--side ashvini|stochocc|both] [--stochocc-root DIR] [--foraois-src DIR] [-n N]

A specification is a list of cells (kind "presets": preset x history, with the coupling) or the trees of a history file (kind "panel"). Task I is the I-th cell.
DIR holds the history file named in the specification and receives A_*.json (Ashvini) and S_*.json (stochocc); a side whose output exists is skipped. The cluster
job scripts in parity/ozstar/ call the same side scripts with the same arguments. A realisation's seed is derived from the cell, so any task can be rerun alone.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

PARITY = Path(__file__).resolve().parent / "parity"


def cells(spec: dict, root: Path | None = None) -> list[dict]:
    """The tasks of a specification, in order. Each has a label (used in output file names) and the arguments of the side scripts."""
    if spec["kind"] == "presets":
        return [dict(label=f"{c['preset']}_{seed}", preset=c["preset"], seed=seed, eps=c["eps"])
                for c in spec["cells"] for seed in c["seeds"]]
    if spec["kind"] == "panel":
        import numpy as np
        keys = [str(k) for k in np.load(Path(root) / spec["histories"])["keys"]]
        return [dict(label=k, key=k) for k in keys]
    raise ValueError(f"unknown kind {spec['kind']!r}")


def commands(spec, cell, root, out, n, side, stochocc_root=None, foraois_src=""):
    """(cwd, environment additions, argument list) of each side that has no output yet."""
    h = str(Path(root) / spec["histories"])
    jobs = []
    if spec["kind"] == "presets":
        a = f"{out}/A_{cell['label']}.json"
        s = f"{out}/S_{cell['label']}.json"
        a_cmd = [sys.executable, str(PARITY / "ashvini_side.py"), h, cell["preset"], str(cell["eps"]), a, "--n", str(n), "--only", str(cell["seed"])]
        s_cmd = [sys.executable, str(PARITY / "stochocc_side.py"), cell["preset"], str(cell["eps"]), s, "--n", str(n), "--only", str(cell["seed"])]
    else:
        a = f"{out}/A_{cell['key']}.json"
        s = f"{out}/S_{cell['key']}.json"
        a_cmd = [sys.executable, str(PARITY / "ashvini_panel_side.py"), h, a, "--n", str(n), "--only", cell["key"]]
        s_cmd = [sys.executable, str(PARITY / "stochocc_panel_side.py"), h, s, "--n", str(n), "--only", cell["key"]]
    if side in ("ashvini", "both") and not (Path(a).exists() and Path(a).stat().st_size):
        jobs.append((None, {}, a_cmd))
    if side in ("stochocc", "both") and not (Path(s).exists() and Path(s).stat().st_size):
        if not stochocc_root:
            raise SystemExit("the stochocc side needs --stochocc-root")
        env = {"PYTHONPATH": os.pathsep.join([f"{stochocc_root}/src", f"{stochocc_root}/analysis", foraois_src]),
               "DATA_DIR": f"{stochocc_root}/data/stellar_lifetimes"}
        jobs.append((stochocc_root, env, s_cmd))
    return jobs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("spec")
    ap.add_argument("--list", action="store_true", help="print the tasks and exit")
    ap.add_argument("--task", type=int)
    ap.add_argument("--root", default=".", help="directory holding the history file")
    ap.add_argument("--outdir", default=None, help="default: <root>/results_<spec name>")
    ap.add_argument("--side", default="ashvini", choices=("ashvini", "stochocc", "both"))
    ap.add_argument("--stochocc-root", default=os.environ.get("STOCHOCC_ROOT"))
    ap.add_argument("--foraois-src", default=os.environ.get("FORAOIS_SRC", ""))
    ap.add_argument("-n", type=int, default=None, help="realisations per cell (default: the specification's)")
    a = ap.parse_args(argv)
    spec = json.loads(Path(a.spec).read_text())
    tasks = cells(spec, a.root)
    if a.list or a.task is None:
        for i, c in enumerate(tasks):
            print(i, c["label"], c.get("eps", ""))
        return 0
    out = Path(a.outdir or Path(a.root) / f"results_{spec['name']}")
    out.mkdir(parents=True, exist_ok=True)
    n = a.n or spec["n"]
    for cwd, env, cmd in commands(spec, tasks[a.task], a.root, out, n, a.side, a.stochocc_root, a.foraois_src):
        print("run:", " ".join(cmd), flush=True)
        subprocess.run(cmd, cwd=cwd, env={**os.environ, **env}, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
