"""
Provenance: which code, which parameters and which environment produced a result.

Everything here only reads state (git, files, installed packages); nothing modifies the repository.
"""
from __future__ import annotations

import dataclasses
import hashlib
import importlib.metadata as md
import inspect
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

# .../Ashvini/paper_drivers/provenance.py -> .../Ashvini
REPO_ROOT = Path(__file__).resolve().parents[1]

# Paths inside the repository whose state decides whether a result can be reproduced from a commit. Anything else
# (figures, notebooks, other scripts' outputs) can be dirty without changing a number.
DEFAULT_WATCH = ("ashvini", "paper_drivers", "papers", "paper_reservoir_params.yaml", "run_params.yaml")

KEY_PACKAGES = ("numpy", "scipy", "astropy", "numba", "h5py", "pyyaml", "matplotlib", "pandas")
THREAD_VARS = ("OMP_NUM_THREADS", "NUMBA_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")


# ------------------------------------------------------------------------------------------------------------------
# Hashing
# ------------------------------------------------------------------------------------------------------------------
def sha256_file(path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def sha256_npz_content(path) -> str:
    """
    SHA-256 of the arrays in an .npz file (names, dtypes, shapes and bytes), not of the file.

    ``np.savez`` stores a timestamp in the zip, so two runs that write identical arrays produce files with different file
    hashes. This digest is equal for them, and is what to compare when asking whether two runs agree bit for bit.
    """
    import numpy as np
    h = hashlib.sha256()
    with np.load(path) as z:
        for name in sorted(z.files):
            a = np.ascontiguousarray(z[name])
            h.update(f"{name}|{a.dtype}|{a.shape}|".encode())
            h.update(a.tobytes())
    return h.hexdigest()


def _json_default(obj):
    """Make numpy scalars and arrays, paths, sets and dataclasses JSON-serialisable and therefore hashable."""
    try:
        import numpy as np
        if isinstance(obj, np.generic):
            return obj.item()
        if isinstance(obj, np.ndarray):
            return obj.tolist()
    except ImportError:                                     # pragma: no cover
        pass
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (set, frozenset)):
        return sorted(obj)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return dataclasses.asdict(obj)
    raise TypeError(f"cannot serialise {type(obj).__name__} for provenance")


def canonical_json(obj) -> str:
    """Deterministic JSON: sorted keys, no whitespace. Two equal specifications give identical text and hashes."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=_json_default)


def sha256_obj(obj) -> str:
    return hashlib.sha256(canonical_json(obj).encode()).hexdigest()


# ------------------------------------------------------------------------------------------------------------------
# Git
# ------------------------------------------------------------------------------------------------------------------
def _git(path, *args):
    return subprocess.run(["git", "-C", str(path), *args], capture_output=True, text=True, timeout=60)


def git_state(path, watch=DEFAULT_WATCH) -> dict:
    """
    Commit, branch and whether the watched paths differ from that commit.

    ``dirty`` is True when any watched path has a modified, deleted, staged or untracked file. Each such file is listed
    with its git status code and (if it still exists) its SHA-256, so a run made from a dirty tree can still be
    described exactly. Paths outside ``watch`` are ignored. ``commit`` is None if ``path`` is not a git repository.
    """
    path = Path(path)
    head = _git(path, "rev-parse", "HEAD")
    if head.returncode != 0:
        return dict(path=str(path), commit=None, branch=None, dirty=True, dirty_files=[], error=head.stderr.strip())
    branch = _git(path, "rev-parse", "--abbrev-ref", "HEAD").stdout.strip()
    existing = [w for w in watch if (path / w).exists()]
    status = _git(path, "status", "--porcelain", "--untracked-files=all", "--", *existing) if existing else None
    files = []
    if status is not None:
        for line in status.stdout.splitlines():
            code, name = line[:2], line[3:]
            if " -> " in name:                              # a rename lists "old -> new"; the new name is what exists
                name = name.split(" -> ")[1]
            name = name.strip('"')
            f = path / name
            files.append(dict(path=name, status=code.strip() or "?", sha256=sha256_file(f) if f.is_file() else None))
    return dict(path=str(path), commit=head.stdout.strip(), branch=branch, dirty=bool(files), dirty_files=files)


# ------------------------------------------------------------------------------------------------------------------
# Code that was actually imported
# ------------------------------------------------------------------------------------------------------------------
def loaded_module_hashes(repo_root=REPO_ROOT, package: str = "ashvini") -> dict:
    """
    SHA-256 of every source file of ``package`` that is currently imported.

    Call this at the end of a run: it then covers modules imported lazily as well as at the top of the script, which is
    what makes the record independent of what the author remembers the run to have used.
    """
    root = (Path(repo_root) / package).resolve()
    out = {}
    for mod in list(sys.modules.values()):
        f = getattr(mod, "__file__", None)
        if not f or not str(f).endswith(".py"):
            continue
        f = Path(f).resolve()
        try:
            rel = f.relative_to(Path(repo_root).resolve())
        except ValueError:
            continue
        if root in f.parents:
            out[str(rel)] = sha256_file(f)
    return dict(sorted(out.items()))


# ------------------------------------------------------------------------------------------------------------------
# Environment
# ------------------------------------------------------------------------------------------------------------------
def environment() -> dict:
    """Interpreter, platform, thread settings and installed package versions (the full list is hashed and stored)."""
    pkgs = {}
    for d in md.distributions():
        name = d.metadata["Name"]
        if name:
            pkgs[name.lower()] = d.version
    pkgs = dict(sorted(pkgs.items()))
    return dict(
        python=sys.version.split()[0], implementation=platform.python_implementation(),
        platform=platform.platform(), machine=platform.machine(), hostname=platform.node(),
        threads={k: os.environ.get(k) for k in THREAD_VARS},
        key_packages={k: pkgs.get(k) for k in KEY_PACKAGES},
        packages_sha256=sha256_obj(list(pkgs.items())), packages_all=pkgs,
    )


# ------------------------------------------------------------------------------------------------------------------
# Parameters
# ------------------------------------------------------------------------------------------------------------------
def resolved_kwargs(func, overrides: dict | None = None) -> dict:
    """
    The complete keyword arguments of ``func`` for a call: every default filled in, then the overrides applied.

    This is what a run specification stores, so a change to a library default changes the specification and its hash
    (the failure that let ``eta_acc`` drift out of step with the paper). A key in ``overrides`` that is not a parameter
    of ``func`` is an error, which catches typos that would otherwise be silently ignored.
    """
    overrides = dict(overrides or {})
    sig = inspect.signature(func)
    out = {n: p.default for n, p in sig.parameters.items()
           if p.default is not inspect.Parameter.empty and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)}
    # A function that takes **overrides and carries a ``defaults`` dictionary (the paper driver's ``run``) has its
    # settings in that dictionary, so they are resolved from it as well.
    carried = getattr(func, "defaults", None)
    if carried is not None:
        out.update(carried)
    unknown = sorted(set(overrides) - set(out) - {n for n, p in sig.parameters.items()
                                                  if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)})
    if unknown:
        raise TypeError(f"{getattr(func, '__name__', func)} has no parameter(s) {unknown}")
    out.update(overrides)
    return out


def paper_parameters() -> dict:
    """The fiducial parameter set (``ashvini.paper_reservoir_params.PAPER_PARAMS``) as a plain dictionary."""
    from ashvini.paper_reservoir_params import PAPER_PARAMS
    return dataclasses.asdict(PAPER_PARAMS)
