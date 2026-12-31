"""
The reference integrator: the grid model solved with scipy's solve_ivp, one halo and one step at a time.

The production integrators (integrators/grid.py, integrators/events.py) advance the reservoirs with closed-form steps. This module is the
slow, independent check on them: the same five ODEs (gas, stars, gas metals, stellar metals, dust) and the black hole, with the right-hand
sides below handed to LSODA over each step of the tree's redshift grid. tests/test_run1.py checks that the two agree to the accuracy
of the closed-form approximation; tests/test_sigma_feedback.py and tests/test_config.py check it with sigma feedback and with another
configuration. Nothing in the package imports it.

Per halo it takes 0.15 to 0.3 s for a 200-step history, mostly solve_ivp call overhead (5 calls per step).
"""
import numpy as np
from scipy.integrate import solve_ivp

from .. import utils
from ..components import black_hole_pznk11 as bh_growth
from ..components import blackholes, wind_model
from ..components.chemistry import igm_metallicity, supernovae_per_msun
from ..components.delay import delay_lookback_index as _delay_lookback_index, effective_sn_type as _effective_sn_type, step_feedback_type as _step_feedback_type
from ..components.inflow import gas_inflow_rate, smoothed_growth_rate
from ..config import resolve
from ..processes.black_holes import strict_eddington_step as _bh_growth_step
from ..processes.star_formation import time_freefall

method = "LSODA"


def star_formation_rate(
    t,  # cosmic time
    gas_mass,
    cfg=None,
):
    """
    Equation 2 in Menon et al 2024: SFR = eps_ff / t_ff * M_gas, eps_ff = cfg.sf.efficiency.
    """

    redshift = utils.z_at_time(t)

    star_formation_rate = (resolve(cfg).sf.efficiency / time_freefall(redshift)) * gas_mass
    return np.asarray(star_formation_rate)


def update_gas_reservoir(
    t,
    gas_mass,
    gas_accretion_rate,
    halo_mass,
    stellar_metallicity,
    past_sfr,
    kind="delayed",
    bh_accretion_rate=0.0,
    agn_wind_growth_rate=0.0,
    bh_mass_for_wind=0.0,
    cfg=None,
):
    """
    Eqn 1 in Menon et al 2024 with 2 and 3 substituted, plus two BH-related
    terms:

    - bh_accretion_rate: mass flowing from the gas reservoir into the black
      hole itself (this step's own growth rate, always instantaneous --
      the accretion event and the reservoir it draws down happen at the
      same time by construction, regardless of whether the *wind* it later
      powers is delayed). This is a genuine gas-mass sink: BH growth was
      previously computed from gas_mass without ever depleting it, an
      inconsistency with the star-formation term below (which does deplete
      it) -- fixed here so BH growth and star formation compete for the
      same finite gas budget, as they physically must.
    - agn_wind_growth_rate: the BH growth rate the AGN wind term is
      computed from -- may equal bh_accretion_rate (no AGN delay
      configured, PARAMS.bh.feedback_delay_time=0) or be an earlier,
      delayed value (mirroring the SN delayed-feedback mechanism, see
      main.py's _delay_lookback_index), representing that the wind a
      given accretion episode powers isn't launched until some time later.
    - bh_mass_for_wind: the (step-midpoint-frozen) M_BH used only by
      blackholes.agn_wind_mass_rate's optional M-sigma self-regulation coupling
      (black_holes.sigma_feedback.enabled); ignored when that's disabled,
      the default. Frozen rather than evolving with `t` for the same
      reason agn_wind_growth_rate/halo_mass/stellar_metallicity already
      are -- see blackholes.agn_wind_mass_rate's docstring.
    """

    redshift = utils.z_at_time(t)
    present_sfr = star_formation_rate(t, gas_mass=gas_mass, cfg=cfg)
    wind_sfr = past_sfr

    if kind == "no":
        wind_sfr = 0
    if kind == "instantaneous":
        wind_sfr = present_sfr

    gas_mass_evolution_rate = (
        gas_accretion_rate
        - present_sfr
        - wind_model.mass_loading_factor(redshift, halo_mass, stellar_metallicity, cfg) * wind_sfr
        - bh_accretion_rate
        - blackholes.agn_wind_mass_rate(
            agn_wind_growth_rate,
            bh_mass=bh_mass_for_wind,
            halo_mass=halo_mass,
            redshift=redshift,
            **({} if cfg is None else {"cfg": cfg}),
        )
    )
    return np.asarray(gas_mass_evolution_rate)


def evolve_gas_metals(
    t,
    gas_metal_mass,
    gas_mass,
    gas_accretion_rate,
    halo_mass,
    stellar_metallicity,
    past_sfr,
    kind="delayed",
    cfg=None,
    agn_wind=0.0,
):
    """
    Gas-phase metal mass. gas_mass is the (frozen) gas mass used for the metal fraction in the
    wind-removal term; metals are locked into stars at the rate e_ff/t_ff * M_Z, which does not need
    the gas mass and so also applies to a reservoir that is empty at the start of the step.
    """
    cfg = resolve(cfg)
    redshift = utils.z_at_time(t)
    present_sfr = star_formation_rate(t, gas_mass=gas_mass, cfg=cfg)
    wind_sfr = past_sfr

    if kind == "no":
        wind_sfr = 0.0
    if kind == "instantaneous":
        wind_sfr = present_sfr

    gas_metals_rate = (
        (igm_metallicity(cfg) * gas_accretion_rate)  # Enriched gas accreting from IGM
        - (cfg.sf.efficiency / time_freefall(redshift)) * gas_metal_mass  # Removal from ISM during star formation
        + (cfg.metals.Z_yield * wind_sfr)  # Delayed enrichment of ISM by dying stars
    )
    if gas_mass > 0.0:
        gas_metals_rate -= (
            wind_model.mass_loading_factor(redshift, halo_mass, stellar_metallicity, cfg)
            * (gas_metal_mass / gas_mass)
            * wind_sfr
        )  # Delayed removal from ISM by SN feedback
        gas_metals_rate -= agn_wind * gas_metal_mass / gas_mass  # removal by the AGN wind

    return gas_metals_rate


def evolve_stars_metals(
    t,
    gas_metals,
    gas_mass=None,
    cfg=None,
):
    """Metals locked into stars: the gas-phase metal mass times the specific star formation rate e_ff/t_ff."""
    return (resolve(cfg).sf.efficiency / time_freefall(utils.z_at_time(t))) * gas_metals


def update_dust_reservoir(
    t,
    dust_mass,
    gas_mass,
    halo_mass,
    wind_sfr,
    stellar_metallicity,
    cfg=None,
    agn_wind=0.0,
):
    """
    Dust mass evolution, driven by wind_sfr: the star formation rate that drives supernova feedback
    (zero for supernova.type "no", the present rate for "instantaneous", the delayed rate for
    "delayed"), so dust, metals and gas all follow the same feedback switch.

        dM_d/dt = Y_d * SFR_wind                          (production by dying stars)
                  - nu_SN * SFR_wind * M_swept * (M_d/M_gas) * f_gas   (destruction in supernova shocks)
                  - (M_d/M_gas) * eta_w * SFR_wind        (removal by the supernova wind)

    nu_SN is the number of supernovae per Msun of stars formed (imf.nu_SN); the swept-up gas mass M_swept
    carries the dust-to-gas ratio M_d/M_gas, so the dust destroyed per supernova is M_swept * M_d/M_gas, not a
    fixed mass; f_gas = 1 - exp(-(M_gas/M_crit)^alpha) switches destruction off in gas-poor haloes.
    """
    cfg = resolve(cfg)
    d = cfg.dust
    growth_rate = d.dust_yield * wind_sfr

    if gas_mass <= 0:
        return np.asarray(growth_rate)

    dust_loading = 1 - np.exp(-((gas_mass / d.m_crit) ** d.dust_alpha))
    redshift = utils.z_at_time(t)
    ml = wind_model.mass_loading_factor(redshift, halo_mass, stellar_metallicity, cfg)
    loss_per_dust = (supernovae_per_msun(cfg) * d.m_swept * dust_loading + ml) * wind_sfr / gas_mass + agn_wind / gas_mass

    return np.asarray(growth_rate - loss_per_dust * dust_mass)


def black_hole_growth_rate(t, M_BH, gas_mass, cfg=None):
    """
    dM_BH/dt (Msun/Gyr): gas-supply-limited growth capped at
    eddington_multiplier x the Eddington rate (eddington_multiplier=1 by
    default; >1 allows super-Eddington growth, per PARAMS.bh.
    eddington_multiplier). M_BH (the ODE state) is the first argument
    after t, matching the calling convention the other RHS functions in
    this package (update_gas_reservoir, evolve_gas_metals, ...) already
    use for solve_ivp.
    """
    bh = resolve(cfg).bh
    redshift = utils.z_at_time(t)
    growth_rate = (bh.efficiency / time_freefall(redshift)) * gas_mass
    growth_rate = min(growth_rate, bh.eddington_multiplier * bh_growth.eddington_bh_growth(M_BH))
    return np.asarray(growth_rate)


def run1_scalar(halo_mass, halo_mass_rate, redshift, config=None):
    """
    Original per-halo, per-timestep solve_ivp integrator.

    Kept as a reference implementation for validating run1()/run_forest()
    below (see tests/test_run1.py::test_vectorized_matches_scalar_reference)
    -- the same role foraois' build_tree() plays alongside its vectorised
    build_forest_numpy()/build_forest_numba() backends. Not used by run().
    """
    cfg = resolve(config)
    if cfg.sf.return_fraction:
        raise NotImplementedError("the reference solver has no stellar mass return (star_formation.return_fraction)")
    cosmic_time = utils.time_at_z(redshift)  # Gyr

    n = len(cosmic_time)
    gas_mass = np.zeros(n)
    gas_metals = np.zeros(n)
    stars_mass = np.zeros(n)
    stars_metals = np.zeros(n)
    sfr = np.zeros(n)
    stellar_metallicity = np.zeros(n)
    dust_mass = np.zeros(n)
    bh_mass = np.zeros(n)

    gas_accretion_rate = gas_inflow_rate(
        redshift, halo_mass, smoothed_growth_rate(redshift, halo_mass_rate, config), cfg=config
    )

    eff_sn_type = _effective_sn_type(cfg)
    growth_cap = cfg.bh.sigma_feedback.growth_cap_enabled
    delay_idx = _delay_lookback_index(cosmic_time, cfg.sn.delay_time)
    agn_delay_idx = _delay_lookback_index(cosmic_time, cfg.bh.feedback_delay_time)
    bh_growth_rate_history = np.zeros(n)

    for j in range(1, n):
        t_span = [cosmic_time[j - 1], cosmic_time[j]]

        has_delay_history = delay_idx[j] >= 0
        feedback_type = _step_feedback_type(eff_sn_type, has_delay_history)
        # The star formation rate that drives supernova feedback, for gas, metals and dust alike:
        # zero ("no"), the delayed rate ("delayed"), or the present rate ("instantaneous", frozen at the
        # start of the step for the metals and dust, as in the vectorised path).
        if feedback_type == "delayed":
            sfr_feedback = sfr[delay_idx[j]]
        elif feedback_type == "instantaneous":
            sfr_feedback = star_formation_rate(t_span[0], gas_mass[j - 1], cfg=cfg)
        else:
            sfr_feedback = 0.0

        # Black hole seeding + growth (computed before gas mass, since gas
        # mass's AGN wind term needs this step's BH growth rate)
        gas_metallicity_prev = (
            gas_metals[j - 1] / gas_mass[j - 1] if gas_mass[j - 1] > 0 else 0.0
        )
        newly_seeded, seed_mass = bh_growth.seeding_mask_and_mass(
            halo_mass[j - 1],
            redshift[j - 1],
            gas_metallicity_prev,
            bh_mass[j - 1] > 0,
            cfg=cfg,
        )
        bh_mass_y0 = float(seed_mass) if bool(newly_seeded) else bh_mass[j - 1]

        sol = solve_ivp(
            black_hole_growth_rate,
            t_span,
            [bh_mass_y0],
            method=method,
            args=(gas_mass[j - 1], cfg),
        )
        bh_mass[j] = max(sol.y[0, -1], 0.0)
        # Optional hard cap at PZNK11's predicted ceiling (see run_forest's
        # matching comment): dM_BH/dt is never negative in this model, so
        # clipping solve_ivp's endpoint result is exactly equivalent to a
        # "freeze once M_BH reaches the ceiling" ODE, without needing to
        # thread the cap into black_hole_growth_rate's own RHS.
        if growth_cap:
            ceiling = bh_growth.growth_ceiling(halo_mass[j - 1], redshift[j - 1], cfg)
            bh_mass[j] = min(bh_mass[j], float(ceiling))
        agn_growth_rate = (bh_mass[j] - bh_mass_y0) / (t_span[1] - t_span[0])
        bh_growth_rate_history[j] = agn_growth_rate

        has_agn_delay_history = agn_delay_idx[j] >= 0
        agn_wind_growth_rate = (
            bh_growth_rate_history[agn_delay_idx[j]] if has_agn_delay_history else 0.0
        )

        # Step-midpoint M_BH, for blackholes.agn_wind_mass_rate's optional
        # M-sigma self-regulation coupling (sigma_feedback_enabled) only --
        # a closed-form estimate (same _bh_growth_step used by
        # run_forest(), evaluated at dt/2 instead of dt) rather than
        # bh_mass[j] itself, so the AGN coupling doesn't depend on the
        # step's own not-yet-known end state. Cheap and unused when
        # sigma_feedback is disabled (the default).
        z_mid = utils.z_at_time(0.5 * (t_span[0] + t_span[1]))
        A_bh_mid = (cfg.bh.efficiency / time_freefall(z_mid)) * gas_mass[j - 1]
        kappa_edd = bh_growth.EDDINGTON_RATE_PER_UNIT_MASS * cfg.bh.eddington_multiplier
        bh_mass_mid = float(
            _bh_growth_step(bh_mass_y0, A_bh_mid, kappa_edd, 0.5 * (t_span[1] - t_span[0]))
        )
        if growth_cap:
            bh_mass_mid = min(bh_mass_mid, float(bh_growth.growth_ceiling(halo_mass[j - 1], z_mid, cfg)))

        # Update gas mass and stellar mass together: the stars formed in the step are the integral of
        # the star formation rate of the evolving gas, not of the gas mass at the start of the step.
        gas_args = (
            gas_accretion_rate[j - 1],
            halo_mass[j - 1],
            stellar_metallicity[j - 1],
            sfr_feedback,
            feedback_type,
            agn_growth_rate,       # instantaneous: BH's own accretion, a gas-mass sink
            agn_wind_growth_rate,  # possibly delayed: drives the AGN wind term
            bh_mass_mid,           # step-midpoint M_BH, for the AGN coupling switch
            config,
        )
        sol = solve_ivp(
            lambda t, y: [
                float(update_gas_reservoir(t, y[0], *gas_args)),
                float(star_formation_rate(t, y[0], cfg=cfg)),
            ],
            t_span,
            [gas_mass[j - 1], stars_mass[j - 1]],
            method=method,
        )
        gas_mass[j], stars_mass[j] = sol.y[0, -1], sol.y[1, -1]

        # the AGN wind carries metals and dust out in proportion to the gas it removes
        agn_wind = float(blackholes.agn_wind_mass_rate(agn_wind_growth_rate, bh_mass=bh_mass_mid, halo_mass=halo_mass[j - 1],
                                                       redshift=z_mid, **({} if cfg is None else {"cfg": cfg})))

        # Update gas metals and stellar metals together (metals are locked into stars at e_ff/t_ff * M_Z)
        metal_args = (
            gas_mass[j - 1],
            gas_accretion_rate[j - 1],
            halo_mass[j - 1],
            stellar_metallicity[j - 1],
            sfr_feedback,
            feedback_type,
            cfg,
            agn_wind,
        )
        sol = solve_ivp(
            lambda t, y: [
                float(evolve_gas_metals(t, y[0], *metal_args)),
                float(evolve_stars_metals(t, y[0], cfg=cfg)),
            ],
            t_span,
            [gas_metals[j - 1], stars_metals[j - 1]],
            method=method,
        )
        gas_metals[j], stars_metals[j] = sol.y[0, -1], sol.y[1, -1]

        # Update dust mass (driven by the same star formation rate as the supernova wind)
        sol = solve_ivp(
            update_dust_reservoir,
            t_span,
            [dust_mass[j - 1]],
            method=method,
            args=(
                gas_mass[j - 1],
                halo_mass[j - 1],
                sfr_feedback,
                stellar_metallicity[j - 1],
                cfg,
                agn_wind,
            ),
        )
        dust_mass[j] = sol.y[0, -1]

        # Enforce non-negativity (gas_mass first -- see run_forest's
        # matching comment for why sfr must be computed from the clamped
        # value, not solve_ivp's raw output)
        gas_mass[j] = max(gas_mass[j], 0.0)

        # Star formation rate at current time
        sfr[j] = star_formation_rate(cosmic_time[j], gas_mass[j], cfg=cfg)

        gas_metals[j] = max(gas_metals[j], 0.0)
        stars_mass[j] = max(stars_mass[j], 0.0)
        stars_metals[j] = max(stars_metals[j], 0.0)
        dust_mass[j] = max(dust_mass[j], 0.0)
        bh_mass[j] = max(bh_mass[j], 0.0)

        # No gas metals or dust if no gas
        if gas_mass[j] <= 0:
            gas_metals[j] = 0.0
            dust_mass[j] = 0.0

        # Stellar metallicity
        if stars_mass[j] > 0:
            stellar_metallicity[j] = stars_metals[j] / stars_mass[j]
        else:
            stellar_metallicity[j] = 0.0
            stars_metals[j] = 0.0

    return {
        "gas_mass": gas_mass,
        "stars_mass": stars_mass,
        "gas_metals": gas_metals,
        "stars_metals": stars_metals,
        "dust_mass": dust_mass,
        "bh_mass": bh_mass,
        "sfr": sfr,
        "cosmic_time": cosmic_time,
        "halo_mass": halo_mass,
        "halo_mass_rate": halo_mass_rate,
        "redshift": redshift,
    }
