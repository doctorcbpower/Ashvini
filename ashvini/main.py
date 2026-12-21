import os
import time
import numpy as np
import h5py

from . import utils as utils
from .run_params import print_config
from .config import resolve
from .integrators.grid import GridIntegrator
from .integrators.events import EventIntegrator

# ---------------------------------------------------------------------------
# Vectorised ODE stepping
# ---------------------------------------------------------------------------
# The reference solve_ivp integrator (reference/solve_ivp.py) profiles at ~0.15-0.28s / halo for a 200-step history,
# dominated by solve_ivp call overhead (995 calls/halo, 5 per step -- see the
# code audit, Section 3). Two of the five ODEs (stars_mass, stars_metals)
# don't actually depend on the solved state within a step -- their RHS only
# depends on t (through the redshift lookup) and on quantities already fixed
# at the start of the step -- so they're pure integrals over t, replaced
# below by closed-form quadrature. The other three (gas_mass, gas_metals,
# dust_mass) are affine ODEs of the form dy/dt = forcing - decay*y, where
# forcing/decay vary slowly across a step through their redshift dependence;
# freezing them at the step midpoint admits a closed-form exponential-
# integrator update in place of solve_ivp. Because every halo in a forest
# shares the same cosmic_time/redshift grid, this collapses the entire
# per-halo Python loop into array arithmetic over all N haloes at once,
# replacing joblib+solve_ivp with vectorised NumPy -- the same strategy
# pymctrees already uses for its own tree-building hot loop.
#
# This is a genuine change in the numerical integration scheme (not just an
# interpolation swap), so reference/solve_ivp.py is kept as a slow-but-trusted
# reference and tests/test_run1.py cross-checks the two implementations
# agree to within the accuracy expected of this approximation.
# ---------------------------------------------------------------------------


def run_forest(halo_mass, halo_mass_rate, redshift, growth_model=None,
               a_star=None, epsilon=None, r_crit=None, epsilon_f=None, eta_acc=None,
               gas_mass0=0.0, stars_mass0=0.0, config=None):
    """
    Vectorised replacement for joblib.Parallel(reference.solve_ivp.run1_scalar): integrates all
    N haloes in halo_mass/halo_mass_rate (shape (N, n)) simultaneously,
    looping only over the n shared redshift steps instead of over N haloes.
    See the module-level comment above for the numerical scheme.

    growth_model, a_star, epsilon, r_crit, epsilon_f, eta_acc : optional
    overrides for the "hobbs_slimdisk" branch's physics parameters, each
    defaulting to None (= use the value in the configuration: config.bh.slimdisk).
    black_hole_slimdisk.py's own functions (nuclear_accretion_rate,
    eddington_rate_std_per_unit_mass, king_agn_wind_rate) already accept
    these as call-time kwargs; what was missing is that this function
    always called them with no override -- these are exactly the parameters
    the 2026 paper's sensitivity scans (spin/epsilon, r_crit, epsilon_f,
    eta_acc/f_am) need to vary run-to-run. growth_model overrides
    config.bh.growth_model; a_star/epsilon/r_crit/epsilon_f/eta_acc are only read when the
    effective growth_model is "hobbs_slimdisk" (silently unused otherwise,
    same as the existing bh.slimdisk config block).

    epsilon, if given, sets the radiative efficiency directly, bypassing
    spin.epsilon_from_spin(a_star) entirely -- the paper's own fiducial
    calculation uses epsilon=0.1 as a free parameter in its own right (see
    Section "Integration of the reservoir equations"), independent of the
    a_star=0.5 -> epsilon=0.0821 spin-derived value used specifically for
    the Novikov-Thorne spin/angular-momentum sensitivity scan (Section
    5.5) -- these are two different, both legitimate, uses of the same
    kappa_edd normalisation, not a bug in either. Passing both a_star and
    epsilon raises ValueError (ambiguous which should win).

    config : Config, optional
    All other parameters come from this configuration (default: config.DEFAULT, the one loaded from
    run_params.yaml). See config.py; nothing is read from module-level copies.

    gas_mass0, stars_mass0 : initial gas/stellar reservoir masses (Msun)
    at redshift[0] (z_seed), each defaulting to 0.0 (this function's prior,
    only behaviour). The paper's own fiducial calculation instead starts
    from M_gas(z_seed)=1e5 Msun, M_star(z_seed)=1e3 Msun (small but
    nonzero, representing whatever pre-existing reservoir a freshly
    resolved halo is assumed to already hold) -- scalars (same initial
    value for every halo) or (N,)-shaped arrays (per-halo).
    """
    if a_star is not None and epsilon is not None:
        raise ValueError("run_forest: pass at most one of a_star, epsilon (ambiguous which should set kappa_edd).")

    halo_mass = np.atleast_2d(halo_mass)
    halo_mass_rate = np.atleast_2d(halo_mass_rate)

    integrator = GridIntegrator(
        config, growth_model=growth_model,
        a_star=a_star, epsilon=epsilon, r_crit=r_crit, epsilon_f=epsilon_f, eta_acc=eta_acc,
    )
    state, cosmic_time = integrator.run(
        halo_mass, halo_mass_rate, redshift, gas_mass0=gas_mass0, stars_mass0=stars_mass0
    )

    return {
        **state.as_dict(),
        "cosmic_time": cosmic_time,
        "halo_mass": halo_mass,
        "halo_mass_rate": halo_mass_rate,
        "redshift": redshift,
    }


def run_events(halo_mass, halo_mass_rate, redshift, config=None, sampler="smooth", seed=None,
               gas_mass0=0.0, stars_mass0=0.0, **integrator_kwargs):
    """
    The same haloes as run_forest, followed by the event integrator (integrators/events.py): individual supernovae at their own
    times. sampler is "smooth" (the expected supernovae, no randomness) or "stochastic" (seeded by `seed`).
    Returns the run_forest dictionary plus "ejected_mass" (cumulative gas removed), "returned_mass" (cumulative
    gas that fell back, zero unless events.recycling_fraction > 0) and "n_explosions" (per halo).
    """
    halo_mass = np.atleast_2d(halo_mass)
    halo_mass_rate = np.atleast_2d(halo_mass_rate)
    integrator = EventIntegrator(config, sampler=sampler, seed=seed, **integrator_kwargs)
    state, cosmic_time = integrator.run(halo_mass, halo_mass_rate, redshift, gas_mass0=gas_mass0, stars_mass0=stars_mass0)
    return {
        **state.as_dict(),
        "cosmic_time": cosmic_time,
        "halo_mass": halo_mass,
        "halo_mass_rate": halo_mass_rate,
        "redshift": redshift,
        "ejected_mass": integrator.ejected,
        "returned_mass": integrator.returned,
        "n_explosions": integrator.explosions,
    }


def run1(halo_mass, halo_mass_rate, redshift, config=None):
    """
    Vectorised single-halo integrator (fast path, replaces the old
    solve_ivp-based implementation -- see reference/solve_ivp.py for the reference
    version and the module comment above for the numerical scheme).
    """
    result = run_forest(
        np.atleast_2d(halo_mass), np.atleast_2d(halo_mass_rate), redshift, config=config
    )
    return {
        key: (val[0] if key not in ("cosmic_time", "redshift") else val)
        for key, val in result.items()
    }


def run(config=None):
    cfg = resolve(config)
    print_config(cfg)

    if cfg.io.tree_source == "pymctrees":
        from .trees import pymctrees_adapter

        p = cfg.io.pymctrees
        if p is None:
            raise ValueError(
                "basics.tree_source is 'pymctrees' but basics.pymctrees is "
                "not configured in run_params.yaml -- see PymctreesSourceParams "
                "in run_params.py for the required fields (at minimum 'config', "
                "a path to a pymctrees YAML config)."
            )
        print(f"\nGenerating trees live via pymctrees ({p.config}) instead of reading a file...")
        halo_masses, halo_mass_rates, redshifts, _merger_mass = pymctrees_adapter.build_forest_live(
            pymctrees_config_path=p.config, mass_bin=cfg.io.mass_bin,
            n_halos=p.n_halos, z0=p.z0, z_max=p.z_max, dz=p.dz,
            m_res=p.m_res, backend=p.backend, seed=p.seed,
        )
        # _merger_mass (per-halo, per-step discrete merger events) is
        # already folded into halo_mass_rates above -- returned separately
        # too, for any future merger-triggered physics (e.g. a starburst on
        # top of the baseline accretion-driven rate), not consumed that way
        # by run_forest() yet. Available here for callers that want it
        # directly via pymctrees_adapter.build_forest_live() instead of
        # run().
    elif cfg.io.tree_source == "file":
        halo_masses, halo_mass_rates, redshifts = utils.read_trees(
            file_path=cfg.io.tree_file, mass_bin=cfg.io.mass_bin
        )
    else:
        raise ValueError(
            f"Unknown basics.tree_source '{cfg.io.tree_source}' -- must be "
            "'file' or 'pymctrees'."
        )

    N_halos = np.shape(halo_masses)[0]
    print(f"Running {N_halos} halos (vectorised across all haloes at once)...")
    t0 = time.perf_counter()
    combined = run_forest(halo_masses, halo_mass_rates, redshifts, config=cfg)
    print(f"Done in {time.perf_counter() - t0:.2f} s")

    # Output file
    output_file = cfg.io.dir_out + f"mass_bin_{cfg.io.mass_bin}_{cfg.sn.type}.hdf5"
    os.makedirs(os.path.dirname(output_file), exist_ok=True)

    with h5py.File(output_file, "w") as f:
        # Save common 1D arrays at the root
        f.create_dataset("cosmic_time", data=combined["cosmic_time"])
        f.create_dataset("redshift", data=combined["redshift"])

        # Group for halo properties
        grp = f.create_group(f"mass_bin_{cfg.io.mass_bin}")
        for key, val in combined.items():
            if key not in ["cosmic_time", "redshift"]:
                grp.create_dataset(key, data=val)

    print(f"Saved outputs to {output_file}")

from .config import retire_module_values as _retire  # noqa: E402

_retire(__name__, {
    "t_d": "config.sn.delay_time", "sn_type": "config.sn.type", "UV_background": "config.reion.UVB_enabled",
    "agn_delay_time": "config.bh.feedback_delay_time", "e_ff": "config.sf.efficiency",
    "IGM_metallicity": "config.metals.Z_IGM_Zsun", "metallicity_yield": "config.metals.Z_yield",
    "Y_d": "config.dust.dust_yield", "SN_per_Msun": "config.sn.m_sn_max (or imf, m_sn_min)",
    "Alpha": "config.dust.dust_alpha", "M_crit": "config.dust.m_crit", "M_swept": "config.dust.m_swept",
})
