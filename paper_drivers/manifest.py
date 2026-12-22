"""
Run records.

    with Run(spec, outdir) as run:
        ... call Ashvini functions ...
        np.savez(run.path("results.npz"), ...)
        run.add_output("results.npz")

creates ``outdir/<run_id>/`` holding ``spec_resolved.json`` and ``manifest.json``. The manifest says what ran (the resolved
spec and its hash), on what code (git commits of Ashvini and, if given, foraois; whether the watched paths were dirty;
SHA-256 of every Ashvini and driver source file that was imported), in what environment, when, and the SHA-256 of every
output file. A run in production mode refuses to start from a dirty tree, so that its results can be regenerated from the
commit it names.

Command line (from the repository root):
    python -m paper_drivers.manifest check            is the tree clean enough for a production run?
    python -m paper_drivers.manifest verify RUN_DIR   do the output files still match the manifest?
"""
from __future__ import annotations

import datetime as dt
import json
import os
import sys
import time
from pathlib import Path

from .provenance import (DEFAULT_WATCH, REPO_ROOT, environment, git_state, loaded_module_hashes, fiducial_parameters,
                         sha256_file, sha256_npz_content, sha256_obj)
from .runspec import RunSpec

SCHEMA = 1


class DirtyTreeError(RuntimeError):
    """A production run was requested from code that is not exactly a commit."""


def _utc_now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def _describe_dirty(label: str, state: dict) -> str:
    if state.get("commit") is None:
        return f"{label}: not a git repository ({state.get('error', '')})"
    lines = [f"{label} ({state['commit'][:10]}, branch {state['branch']}) has uncommitted changes:"]
    lines += [f"    {f['status']:>2}  {f['path']}" for f in state["dirty_files"]]
    return "\n".join(lines)


class Run:
    """
    One recorded run. Use as a context manager.

    production=True   (default) the run is a candidate for a number in the paper: refuse to start if Ashvini (or foraois, if
                      ``foraois_root`` or the FORAOIS_ROOT environment variable names it) is dirty or not a git repository.
    allow_dirty=True  start anyway; the dirty files and their hashes are recorded and the grade is 'exploratory'.
    production=False  an exploratory run: no refusal, grade 'exploratory'.
    """

    def __init__(self, spec: RunSpec, outdir, *, production: bool = True, allow_dirty: bool = False,
                 repo_root=REPO_ROOT, watch=DEFAULT_WATCH, foraois_root=None, foraois_watch=("src", "config")):
        self.spec, self.production, self.allow_dirty = spec, production, allow_dirty
        self.repo_root = Path(repo_root)
        self._outputs: list[str] = []
        self.notes: dict = {}

        self.ashvini_state = git_state(self.repo_root, watch)
        foraois_root = foraois_root or os.environ.get("FORAOIS_ROOT")
        self.foraois_state = git_state(foraois_root, foraois_watch) if foraois_root else None

        states = [("Ashvini", self.ashvini_state)] + ([("foraois", self.foraois_state)] if self.foraois_state else [])
        unclean = [(label, s) for label, s in states if s["dirty"]]
        if production and unclean and not allow_dirty:
            raise DirtyTreeError(
                "production run refused.\n" + "\n".join(_describe_dirty(l, s) for l, s in unclean) +
                "\nCommit the changes, or pass allow_dirty=True (the run is then graded 'exploratory').")
        self.grade = "production" if (production and not unclean) else "exploratory"

        self.resolved = spec.resolved()
        self.spec_sha256 = sha256_obj(self.resolved)
        self.started = _utc_now()
        commit = (self.ashvini_state["commit"] or "nogit")[:8]
        self.run_id = (f"{spec.name}_{self.started:%Y%m%dT%H%M%SZ}_{self.spec_sha256[:8]}_{commit}"
                       + ("-dirty" if self.ashvini_state["dirty"] else ""))
        self.dir = Path(outdir) / self.run_id

    # --- context manager -----------------------------------------------------------------------------------------
    def __enter__(self) -> "Run":
        self.dir.mkdir(parents=True, exist_ok=False)          # a run directory is never reused or overwritten
        (self.dir / "spec_resolved.json").write_text(json.dumps(self.resolved, indent=2, sort_keys=True, default=str) + "\n")
        self._t0 = time.perf_counter()
        self._write("running")
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self._write("failed" if exc_type else "completed", error=repr(exc) if exc_type else None)
        return False                                           # never swallow an exception

    # --- helpers for the caller ----------------------------------------------------------------------------------
    def path(self, name: str) -> Path:
        return self.dir / name

    def note(self, key: str, value) -> None:
        """Attach a fact about this run to the manifest, for example the identity and hash of the tree file it used."""
        self.notes[key] = value

    def add_output(self, path) -> None:
        """Register a file (relative to the run directory, or absolute) to be hashed into the manifest."""
        self._outputs.append(str(path))

    # --- the record ----------------------------------------------------------------------------------------------
    def _write(self, status: str, error: str | None = None) -> None:
        outputs, content = {}, {}
        for p in self._outputs:
            f = Path(p) if Path(p).is_absolute() else self.dir / p
            outputs[p] = sha256_file(f) if f.is_file() else None          # None: registered but missing
            if f.is_file() and f.suffix == ".npz":
                content[p] = sha256_npz_content(f)                        # equal for runs that agree bit for bit
        finished = _utc_now()
        manifest = dict(
            schema=SCHEMA, run_id=self.run_id, name=self.spec.name, purpose=self.spec.purpose,
            grade=self.grade, status=status, error=error,
            production_requested=self.production, allow_dirty=self.allow_dirty,
            started_utc=self.started.isoformat(timespec="seconds"),
            finished_utc=finished.isoformat(timespec="seconds") if status != "running" else None,
            elapsed_s=round(time.perf_counter() - self._t0, 3) if status != "running" else None,
            command=sys.argv, cwd=os.getcwd(),
            spec_sha256=self.spec_sha256, spec=self.resolved,
            ashvini=self.ashvini_state, foraois=self.foraois_state,
            modules={**loaded_module_hashes(self.repo_root, "ashvini"), **loaded_module_hashes(self.repo_root, "paper_drivers"),
                     **loaded_module_hashes(self.repo_root, "papers")},
            environment=environment(), outputs=outputs, output_content_sha256=content, notes=self.notes,
        )
        (self.dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True, default=str) + "\n")


# ------------------------------------------------------------------------------------------------------------------
# Checking a record
# ------------------------------------------------------------------------------------------------------------------
def verify(run_dir) -> list[str]:
    """Problems found in a run directory (empty list: the outputs and the spec are exactly what the manifest records)."""
    run_dir = Path(run_dir)
    problems = []
    m = json.loads((run_dir / "manifest.json").read_text())
    if m["status"] != "completed":
        problems.append(f"status is {m['status']!r}" + (f": {m['error']}" if m.get("error") else ""))
    spec_file = run_dir / "spec_resolved.json"
    if not spec_file.is_file() or sha256_obj(json.loads(spec_file.read_text())) != m["spec_sha256"]:
        problems.append("spec_resolved.json is missing or no longer matches spec_sha256")
    for name, digest in m["outputs"].items():
        f = Path(name) if Path(name).is_absolute() else run_dir / name
        if digest is None:
            problems.append(f"{name}: registered but was not present when the run finished")
        elif not f.is_file():
            problems.append(f"{name}: missing")
        elif sha256_file(f) != digest:
            problems.append(f"{name}: contents differ from the manifest")
    return problems


def check(repo_root=REPO_ROOT, foraois_root=None) -> int:
    """Print whether a production run could start now. Returns 0 if so, 1 if not."""
    states = [("Ashvini", git_state(repo_root))]
    foraois_root = foraois_root or os.environ.get("FORAOIS_ROOT")
    if foraois_root:
        states.append(("foraois", git_state(foraois_root, ("src", "config"))))
    bad = [(l, s) for l, s in states if s["dirty"]]
    for label, s in states:
        print(f"{label}: {s['commit']}  {'DIRTY' if s['dirty'] else 'clean'}")
    for label, s in bad:
        print(_describe_dirty(label, s))
    return 1 if bad else 0


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["check"]:
        return check()
    if argv[:1] == ["verify"] and len(argv) == 2:
        problems = verify(argv[1])
        print("OK: outputs match the manifest" if not problems else "\n".join(problems))
        return 1 if problems else 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
