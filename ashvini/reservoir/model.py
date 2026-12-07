"""
The reservoir model: baryons arrive on a halo, settle in a galaxy and a nucleus according to their angular momentum, form stars
and feed a black hole, and are expelled by the winds that result.

``run`` integrates the model along the halo histories it is given and returns the history of every reservoir. Read it with
``stages.py`` open: the loop below only calls the stages in order, and each stage calls the physics in ``ashvini.processes``.
"""
from __future__ import annotations

import numpy as np

from ..constants import Gyr_s, Msun_g
from . import stages
from .config import ReservoirConfig
from .state import Cohorts, History, Totals
from .world import World, build_world


def run(halo_mass, redshift, seed_mass, cfg: ReservoirConfig | None = None, halo_growth_rate=None) -> dict:
    """
    Integrate the model along halo mass histories.

    halo_mass : (n_halos, n_nodes) halo mass at each node (Msun); redshift : (n_nodes,) descending; seed_mass : black hole
    seed mass (Msun), one value or one per halo. ``cfg`` holds every switch and parameter (``ReservoirConfig``); the default is
    the revised model of the paper. ``halo_growth_rate`` (Msun/Gyr) is needed only for ``inflow='rate'``.

    The model works internally in CGS (g, s, cm). The inputs are converted when the run starts and the results are converted back
    here, so everything returned is in Msun (masses), Msun/Gyr (rates), Gyr (times, free-fall times) and 1/Gyr (``kappa_edd``).

    Returns a dictionary of arrays: the history of each reservoir (``bh_mass``, ``gas_gal``, ``gas_nuc``, ``gas_unavailable``,
    ``stars_gal``, ``stars_nuc``, and the sums ``gas_mass``, ``stars_mass``), the rates (``mdot_in``, ``mdot_out``,
    ``sfr_gal``, ``sfr_nuc``, ``A_bh``), the free-fall times, flags for steps limited by the gas supply, and the baryon budget.
    """
    cfg = ReservoirConfig() if cfg is None else cfg
    world = build_world(cfg, halo_mass, redshift, seed_mass, halo_growth_rate)
    N, n = world.n_halos, world.n_nodes
    hist, cohorts, totals = History(N, n), Cohorts(N, n), Totals(N)
    seed_z = cfg.black_hole.seed_redshift
    hist.bh[:, 0] = world.seed_mass if (seed_z is None or world.redshift[0] <= seed_z) else 0.0

    n_sub = int(cfg.numerics.n_sub)
    for j in range(1, n):
        k = j - 1
        step = stages.describe_step(world, j)
        gn0, gg0, sn0, sg0 = hist.gas_nuc[:, k], hist.gas_gal[:, k], hist.stars_nuc[:, k], hist.stars_gal[:, k]
        bh0 = stages.black_hole_at_start(world, hist, k)

        fresh = stages.accrete(world, step, hist, totals)                                     # 1. inflow
        direct = stages.capture_in_galaxy(world, step, hist, cohorts, fresh, bh0, gn0, gg0, sn0, sg0)   # 2. galaxy cut
        gas_nuc = stages.transfer_to_nucleus(world, step, hist, cohorts, direct, bh0, gn0, sn0)         # 3. nuclear cut
        gas_gal = cohorts.m[:, :k + 1].sum(axis=1)

        gas = stages.Gas(gal=gas_gal, nuc=gas_nuc, stars_gal=sg0, stars_nuc=sn0, bh=bh0)               # 4. use the gas
        tot = stages.StepTotals(N)
        for _ in range(n_sub):
            gas = stages.advance_substep(world, step, cohorts, gas, step.dt / n_sub, tot)

        _record_step(hist, totals, cohorts, step, gas, tot, cfg)

    return _summary(world, hist, totals)


def _record_step(hist: History, totals: Totals, cohorts: Cohorts, step: stages.Step, gas: stages.Gas,
                 tot: stages.StepTotals, cfg: ReservoirConfig) -> None:
    """Write the state at the end of the step into the history."""
    j, k, dt = step.j, step.k, step.dt
    hist.t_ff_nuc[:, j], hist.t_ff_gal[:, j] = tot.t_ff_nuc, tot.t_ff_gal
    hist.A_bh[:, j] = tot.supply
    hist.limiter_nuc[:, j], hist.limiter_gal[:, j], hist.wind_cap[:, j] = tot.limited_nuc, tot.limited_gal, tot.wind_capped
    hist.bh[:, j] = gas.bh
    hist.stars_nuc[:, j], hist.stars_gal[:, j] = gas.stars_nuc, gas.stars_gal
    hist.sfr_nuc[:, j], hist.sfr_gal[:, j] = tot.sf_nuc / dt, tot.sf_gal / dt
    hist.wind_demand[:, j], hist.wind_taken_agn[:, j], hist.wind_taken_sn[:, j] = tot.wind_demand, tot.wind_agn, tot.wind_sn
    totals.outflow += tot.wind_taken + tot.wind_lost
    hist.mdot_out[:, j] = (tot.wind_taken + tot.wind_lost) / dt
    hist.mdot_out_sn[:, j] = tot.wind_sn / dt
    hist.gas_nuc[:, j], hist.gas_gal[:, j] = gas.nuc, gas.gal
    if cfg.black_hole.torque_unretained == "return":
        # returned gas joins the newest cohort if the older cohorts cannot hold it
        cohorts.m[:, k] += np.maximum(hist.gas_gal[:, j] - cohorts.m[:, :k + 1].sum(axis=1), 0.0)


def _summary(world: World, hist: History, totals: Totals) -> dict:
    """The returned dictionary: the history and the checks on it, converted from CGS to Msun, Gyr and Msun/Gyr."""
    N = world.n_halos
    mass = lambda x: x / Msun_g                      # g -> Msun
    rate = lambda x: x * (Gyr_s / Msun_g)            # g/s -> Msun/Gyr
    time = lambda x: x / Gyr_s                       # s -> Gyr
    # baryons: what is in the reservoirs plus what was expelled must equal what arrived
    baryon_now = (hist.gas_gal[:, -1] + hist.gas_nuc[:, -1] + hist.gas_un[:, -1] + hist.stars_gal[:, -1]
                  + hist.stars_nuc[:, -1] + (hist.bh[:, -1] - world.seed_mass) + totals.outflow)
    residual = (baryon_now - totals.inflow) / np.maximum(totals.inflow, Msun_g)

    halo_mass = world.halo_mass_msun
    halo_mass_g = world.halo_mass
    resolved = halo_mass > 0
    first = np.argmax(resolved, axis=1)
    formed = resolved.any(axis=1)
    host_baryons = world.cfg.structure.f_b * halo_mass_g
    with np.errstate(divide="ignore", invalid="ignore"):
        bh_to_host = np.where(resolved, hist.bh / host_baryons, np.nan)
        seed_at_formation = np.where(formed, hist.bh[:, 0] / host_baryons[np.arange(N), first], np.nan)
        budget_ratio = np.where(totals.halo_gain > 0, totals.inflow / (world.cfg.structure.f_b * totals.halo_gain), np.nan)
    z_first = np.where(formed, world.redshift[first], np.nan)

    return dict(
        transfer_nuc=mass(hist.transfer_nuc), bh_to_host_baryons=bh_to_host, seed_over_host_baryons_at_formation=seed_at_formation,
        z_first_resolved=z_first,
        bh_mass=mass(hist.bh), gas_gal=mass(hist.gas_gal), gas_nuc=mass(hist.gas_nuc), gas_unavailable=mass(hist.gas_un),
        stars_gal=mass(hist.stars_gal), stars_nuc=mass(hist.stars_nuc),
        gas_mass=mass(hist.gas_gal + hist.gas_nuc), stars_mass=mass(hist.stars_gal + hist.stars_nuc),
        halo_mass=halo_mass, cosmic_time=world.cosmic_time_gyr, redshift=world.redshift,
        mdot_in=rate(hist.mdot_in), mdot_out=rate(hist.mdot_out), mdot_out_sn=rate(hist.mdot_out_sn), A_bh=rate(hist.A_bh),
        sfr_gal=rate(hist.sfr_gal), sfr_nuc=rate(hist.sfr_nuc), t_ff_gal=time(hist.t_ff_gal), t_ff_nuc=time(hist.t_ff_nuc),
        kappa_edd=world.kappa_edd * Gyr_s,
        limiter_nuc=hist.limiter_nuc, limiter_gal=hist.limiter_gal, wind_cap=hist.wind_cap, wind_demand=mass(hist.wind_demand),
        wind_taken_agn=mass(hist.wind_taken_agn), wind_taken_sn=mass(hist.wind_taken_sn), baryon_residual=residual,
        cum_in=mass(totals.inflow), halo_gain=mass(totals.halo_gain), halo_decrease_clipped=mass(totals.halo_clipped),
        budget_ratio=budget_ratio,
    )
