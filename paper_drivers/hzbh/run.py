"""
Command line entry point: run one specification as a recorded run.

    python -m paper_drivers.hzbh.run SPEC.json --outdir OUT [--cache TREE_CACHE] [--allow-dirty] [--exploratory]

Production mode (the default) refuses to start unless the code is exactly a commit. ``--allow-dirty`` starts anyway and the
run is graded exploratory; ``--exploratory`` is the same without the refusal. PCH08 trees need FORAOIS_ROOT and a --cache.
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from .manifest import DirtyTreeError, Run
from .runspec import RunSpec
from .trees import load_trees


# ---------------------------------------------------------------------------------------------------------------------
# The critical-seed ensemble: the calls to Ashvini that the paper's boundary results rest on.
# ``run_critical_seed`` takes a ``Run`` (which holds the resolved specification) and a ``TreeSet`` and does, in order:
#
#   1. put the halo histories on a time grid uniform in cosmic time (v2: in the model's own cosmology; frozen model: Planck18
#      tables, as ``gen_mvm_production.py`` does);
#   2. if the model uses the rate scheme for inflow (always, for the frozen model), estimate the halo growth rate from the
#      tree with ``paper_reservoir.grumpy_halo_growth_rate``;
#   3. find the critical seed of every tree with the analysis function named in the specification (a bisection on
#      F = M_BH / (f_BH M_star) - 1 at the last node);
#   4. rerun the model once at each critical seed to collect the final state;
#   5. write ``results.npz`` and ``summary.json`` into the run directory and register them in the manifest.
#
# No physics is written here: every model quantity comes from an Ashvini function with the keywords the specification resolved.
# ---------------------------------------------------------------------------------------------------------------------


def _grid_and_masses(kw: dict, trees, grid: dict):
    """Time grid (as redshifts) and halo masses on it, built as the production script does for the chosen model."""
    z_start, z_end, n = grid["z_start"], grid["z_end"], int(grid["n_steps"])
    if "cosmology" in kw:                                     # revised model (v2)
        from ashvini.cosmology import PLANCK18, interpolate_tree_onto_grid, uniform_time_grid
        from .model import _cosmology
        cos = _cosmology(kw["cosmology"]) or PLANCK18          # None is the frozen mixture: Planck18 tables for time
        tz = uniform_time_grid(z_start, z_end, n, cos)
        return tz, interpolate_tree_onto_grid(trees.halo_masses, trees.redshifts, tz, cos)
    from ashvini.paper_reservoir import interpolate_tree_onto_grid       # frozen model
    from ashvini.utils import time_at_z, z_at_time
    tz = z_at_time(np.linspace(time_at_z(np.array([z_start]))[0], time_at_z(np.array([z_end]))[0], n))
    return tz, interpolate_tree_onto_grid(trees.halo_masses, trees.redshifts, tz)


TRAJECTORY_KEYS = ("halo_mass", "gas_gal", "gas_nuc", "gas_hot", "gas_unavailable", "stars_gal", "stars_nuc", "bh_mass",
                   "mdot_in", "mdot_cool", "sfr_gal", "sfr_nuc", "A_bh", "cosmic_time", "redshift")


def _save_trajectories(run, filename, out, seed_mass):
    """Write the histories of every tree (Msun, Gyr, Msun/Gyr) from a model call and register the file in the manifest."""
    np.savez(run.path(filename), seed_mass=np.broadcast_to(seed_mass, (out["bh_mass"].shape[0],)),
             **{k: out[k] for k in TRAJECTORY_KEYS if k in out})   # the frozen model has fewer
    run.add_output(filename)


def run_critical_seed(run, trees) -> dict:
    spec = run.spec
    if not spec.analysis:
        raise ValueError("the specification names no analysis function (e.g. paper_drivers.hzbh.critical_seed:critical_seed)")
    kw = dict(run.resolved["model_kwargs"])
    tz, Mh = _grid_and_masses(kw, trees, spec.inputs["grid"])

    if "cosmology" not in kw or kw.get("inflow") == "rate":
        from ashvini.paper_reservoir import grumpy_halo_growth_rate
        kw["halo_growth_rate"] = grumpy_halo_growth_rate(trees.halo_masses, trees.redshifts, tz)

    akw = dict(run.resolved["analysis_kwargs"])
    akw["return_F"] = True
    Mc, never, above, F = spec.analysis_function()(Mh, tz, **akw, **kw)

    seed = np.where(np.isfinite(Mc), Mc, 1.0)                 # trees with no root are run at 1 Msun and flagged by NaN in Mc
    o = spec.function()(Mh, tz, seed, **kw)
    Mstar, MBH = o["stars_mass"][:, -1], o["bh_mass"][:, -1]
    _save_trajectories(run, "trajectories_critical.npz", o, seed)
    if "fixed_seed_msun" in spec.inputs:                      # the same trees at one seed mass, for plots of the growth
        fixed = float(spec.inputs["fixed_seed_msun"])
        _save_trajectories(run, "trajectories_fixed.npz", spec.function()(Mh, tz, fixed, **kw), fixed)
    nuc_frac = o["stars_nuc"][:, -1] / np.maximum(Mstar, 1e-300)

    np.savez(run.path("results.npz"), M_crit=Mc, never_reaches=never, already_above=above, F=F, M_star=Mstar, M_BH=MBH,
             growth_factor=MBH / np.where(np.isfinite(Mc), Mc, np.nan), nuclear_stellar_fraction=nuc_frac,
             M_halo_final=Mh[:, -1], baryon_residual_max=np.max(np.abs(o["baryon_residual"])), z=tz)
    run.add_output("results.npz")

    summary = dict(
        n_trees=int(Mh.shape[0]), n_nodes=int(Mh.shape[1]), n_without_root=int(np.sum(~np.isfinite(Mc))),
        M_crit_median=float(np.nanmedian(Mc)) if np.any(np.isfinite(Mc)) else None,
        M_crit_p16_p84=[float(x) for x in np.nanpercentile(Mc, [16, 84])] if np.any(np.isfinite(Mc)) else None,
        max_abs_F=float(np.nanmax(np.abs(F))), baryon_residual_max=float(np.max(np.abs(o["baryon_residual"]))),
        nuclear_stellar_fraction_median=float(np.median(nuc_frac)),
    )
    (run.path("summary.json")).write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    run.add_output("summary.json")
    return summary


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
