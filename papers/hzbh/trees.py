"""
Halo histories for a run: built once, stored with a hash, reused.

A tree source is described by a settings dictionary that goes into the run specification:

    {"source": "fixture", "path": "tests/fixtures/merger_trees_fixture.h5", "mass_bin": 1e10}
    {"source": "pch08", "M0_msun": 3e10, "n_trees": 240, "z0": 5.0, "z_max": 25.0, "m_res_msun": 1e4,
     "dz_grid": 0.05, "seed0": 1000, "target_nupper": 0.1}

The fixture is the small tree file in the test suite (5 haloes of the 1e10 Msun bin). It is for smoke tests. "pch08" calls
``ashvini.trees.pch08_main_branch.build_main_branches``, which is seeded (seed0 + tree index) and so reproducible, and needs
foraois (FORAOIS_ROOT). A built set is stored in ``cache_dir/trees_<key>.npz`` next to a JSON sidecar holding the settings,
the foraois commit and the SHA-256 of the npz. The key is a hash of the settings and the foraois commit, so a different
foraois commit never reuses an old file. Loading checks the stored SHA-256 and refuses a file that has changed.
"""
from __future__ import annotations

import dataclasses
import json
import os
import sys
from pathlib import Path

import numpy as np

from paper_drivers.provenance import REPO_ROOT, git_state, sha256_file, sha256_obj


@dataclasses.dataclass
class TreeSet:
    halo_masses: np.ndarray                  # (n_trees, n_nodes), Msun, chronological
    redshifts: np.ndarray                    # (n_nodes,), descending
    stats: np.ndarray | None                 # per-tree PCH08 diagnostics (steps, splits, floor hits), or None
    info: dict                               # what to record in the manifest: source, settings, path, sha256, built


def tree_key(settings: dict, foraois_commit: str | None) -> str:
    return sha256_obj(dict(settings=settings, foraois_commit=foraois_commit))[:16]


def _build_pch08(settings: dict, foraois_root) -> tuple:
    """Generate PCH08 main-progenitor histories. Needs foraois: not available in every environment."""
    if not foraois_root:
        raise RuntimeError("PCH08 trees need foraois: set FORAOIS_ROOT (or pass foraois_root)")
    root = Path(foraois_root)
    sys.path.insert(0, str(root / "src"))
    from ashvini.trees import pch08_main_branch
    hm, zz, stats = pch08_main_branch.build_main_branches(
        str(root / "config" / "menon_power_2024.yml"), settings["M0_msun"], settings["n_trees"], z0=settings["z0"],
        z_max=settings["z_max"], m_res_msun=settings["m_res_msun"], dz_grid=settings["dz_grid"], seed0=settings["seed0"],
        target_nupper=settings.get("target_nupper", 0.1))
    return np.asarray(hm), np.asarray(zz), np.asarray(stats)


def load_trees(settings: dict, cache_dir=None, foraois_root=None, builder=None) -> TreeSet:
    """
    Return the trees described by ``settings``, building and storing them if they are not already in ``cache_dir``.
    ``builder(settings) -> (halo_masses, redshifts, stats)`` replaces the PCH08 call (used by the tests).
    """
    source = settings.get("source")
    if source == "fixture":
        from ashvini import utils
        f = Path(settings["path"])
        f = f if f.is_absolute() else REPO_ROOT / f
        hm, _rate, zz = utils.read_trees(str(f), mass_bin=settings["mass_bin"])
        info = dict(source="fixture", settings=settings, path=str(f), file_sha256=sha256_file(f),
                    n_trees=int(hm.shape[0]), n_nodes=int(hm.shape[1]), built=False)
        return TreeSet(np.asarray(hm), np.asarray(zz), None, info)

    if source != "pch08":
        raise ValueError(f"unknown tree source {source!r}: use 'fixture' or 'pch08'")
    if cache_dir is None:
        raise ValueError("PCH08 trees are stored and reloaded: give cache_dir")
    foraois_root = foraois_root or os.environ.get("FORAOIS_ROOT")
    fstate = git_state(foraois_root, ("src", "config")) if foraois_root else None
    key = tree_key(settings, fstate["commit"] if fstate else None)
    cache_dir = Path(cache_dir)
    npz, side = cache_dir / f"trees_{key}.npz", cache_dir / f"trees_{key}.json"

    if npz.is_file() and side.is_file():
        meta = json.loads(side.read_text())
        if sha256_file(npz) != meta["npz_sha256"]:
            raise RuntimeError(f"{npz} no longer matches its recorded SHA-256: the stored trees have been altered")
        built = False
    else:
        if fstate and fstate["dirty"]:
            print("warning: foraois has uncommitted changes; the trees are stored but not reproducible from its commit")
        hm, zz, stats = (builder or (lambda s: _build_pch08(s, foraois_root)))(settings)
        cache_dir.mkdir(parents=True, exist_ok=True)
        tmp = cache_dir / f"trees_{key}.tmp.npz"
        np.savez(tmp, halo_masses=hm, redshifts=zz, stats=np.zeros(0) if stats is None else stats)
        os.replace(tmp, npz)                                 # the npz appears complete or not at all
        meta = dict(settings=settings, key=key, foraois=fstate, npz_sha256=sha256_file(npz))
        side.write_text(json.dumps(meta, indent=2, sort_keys=True, default=str) + "\n")
        built = True

    with np.load(npz) as z:
        hm, zz, stats = z["halo_masses"], z["redshifts"], z["stats"]
    info = dict(source="pch08", settings=settings, key=key, path=str(npz), file_sha256=meta["npz_sha256"],
                foraois_commit=(meta.get("foraois") or {}).get("commit"), n_trees=int(hm.shape[0]),
                n_nodes=int(hm.shape[1]), built=built)
    return TreeSet(hm, zz, stats if stats.size else None, info)
