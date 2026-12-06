"""
Command line entry point: run one specification as a recorded run.

    python -m paper_drivers.hzbh.run SPEC.json --outdir OUT [--cache TREE_CACHE] [--allow-dirty] [--exploratory]

Production mode (the default) refuses to start unless the code is exactly a commit. ``--allow-dirty`` starts anyway and the
run is graded exploratory; ``--exploratory`` is the same without the refusal. PCH08 trees need FORAOIS_ROOT and a --cache.
"""
from __future__ import annotations

import argparse
import sys

from .ensemble import run_critical_seed
from .manifest import DirtyTreeError, Run
from .runspec import RunSpec
from .trees import load_trees


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("spec", help="run specification (JSON)")
    ap.add_argument("--outdir", required=True, help="directory that will hold the run directory")
    ap.add_argument("--cache", default=None, help="directory for stored PCH08 trees")
    ap.add_argument("--foraois-root", default=None, help="foraois checkout (default: $FORAOIS_ROOT)")
    ap.add_argument("--allow-dirty", action="store_true", help="start from an uncommitted tree; the run is graded exploratory")
    ap.add_argument("--exploratory", action="store_true", help="not a production run: no refusal, graded exploratory")
    a = ap.parse_args(argv)

    spec = RunSpec.from_json(a.spec)
    try:
        run = Run(spec, a.outdir, production=not a.exploratory, allow_dirty=a.allow_dirty, foraois_root=a.foraois_root)
    except DirtyTreeError as e:
        print(e, file=sys.stderr)
        return 1
    with run:
        trees = load_trees(spec.inputs["trees"], cache_dir=a.cache, foraois_root=a.foraois_root)
        run.note("trees", trees.info)
        summary = run_critical_seed(run, trees)
    print(f"run {run.run_id}  grade {run.grade}")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
