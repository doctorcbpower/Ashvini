"""
Critical-seed ensemble: the calls to Ashvini that the paper's boundary results rest on.

``run_critical_seed`` takes a ``Run`` (which holds the resolved specification) and a ``TreeSet`` and does, in order:

  1. put the halo histories on a time grid uniform in cosmic time (v2: in the model's own cosmology; frozen model: Planck18
     tables, as ``gen_mvm_production.py`` does);
  2. if the model uses the rate scheme for inflow (always, for the frozen model), estimate the halo growth rate from the
     tree with ``paper_reservoir.grumpy_halo_growth_rate``;
  3. find the critical seed of every tree with the analysis function named in the specification (a bisection on
     F = M_BH / (f_BH M_star) - 1 at the last node);
  4. rerun the model once at each critical seed to collect the final state;
  5. write ``results.npz`` and ``summary.json`` into the run directory and register them in the manifest.

No physics is written here: every model quantity comes from an Ashvini function with the keywords the specification resolved.
"""
from __future__ import annotations

import json

import numpy as np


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
