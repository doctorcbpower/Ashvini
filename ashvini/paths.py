"""
Where results go.

The repository holds source only. Every script that writes a result, a figure or a table writes it below one output root, outside
the repository, and reads its own earlier results from there:

    export ASHVINI_OUTPUT_DIR=/path/to/outputs      # default: ~/Currentwork/Ashvini

    output_dir("paper_figures")        -> <root>/paper_figures        (created if missing)
    output_dir("shmr_z0", "trees")     -> <root>/shmr_z0/trees

Results worth keeping are archived (Zenodo) and listed with their SHA-256 in the paper's ``data_manifest.json``; see papers/README.md.
"""
from __future__ import annotations

import os
from pathlib import Path

DEFAULT_OUTPUT_ROOT = "~/Currentwork/Ashvini"


def output_root() -> Path:
    """The directory all outputs are written under (``$ASHVINI_OUTPUT_DIR``, else ``~/Currentwork/Ashvini``)."""
    return Path(os.environ.get("ASHVINI_OUTPUT_DIR", DEFAULT_OUTPUT_ROOT)).expanduser().resolve()


def output_dir(*parts: str, create: bool = True) -> Path:
    """``output_root()/parts...``, created unless ``create`` is False."""
    d = output_root().joinpath(*parts)
    if create:
        d.mkdir(parents=True, exist_ok=True)
    return d


def foraois_root() -> Path:
    """
    The foraois checkout (the directory that holds ``src/`` and ``config/``): ``$FORAOIS_ROOT``, else ``~/MyCodes/foraois``.

    foraois makes the merger trees; Ashvini does not depend on it at import time. The commit used for a paper is recorded in
    that paper's REPRODUCE.md.
    """
    root = Path(os.environ.get("FORAOIS_ROOT", "~/MyCodes/foraois")).expanduser()
    if not (root / "config").is_dir():
        raise RuntimeError(f"No foraois checkout at {root}. Set FORAOIS_ROOT to the directory that contains src/ and config/.")
    return root.resolve()


def foraois_config(name: str) -> str:
    """Path of a foraois configuration file, e.g. ``foraois_config("planck2018_camb.yml")``."""
    return str(foraois_root() / "config" / name)
