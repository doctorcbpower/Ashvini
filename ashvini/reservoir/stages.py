"""
The stages of one time step, in the order they run.

    1. accrete                  baryons arrive on the halo
    2. capture_in_galaxy        the part of them with low enough angular momentum settles in the galaxy
    3. transfer_to_nucleus      the part of the galaxy gas with lower angular momentum still reaches the nucleus
    4. advance_substep          star formation and black hole growth draw on the gas, then winds remove gas
                                (repeated n_sub times; once by default)

Each stage reads the state at the start of the step, writes into the history and cohorts, and returns what the next stage
needs. The stages call the physical processes in ``ashvini.processes`` and decide only where each one reads from and writes
to. The order is part of the model: the winds of a step are driven by the stars and black hole growth that step achieved, so
they come last, and every demand on a reservoir is met from its stock at the start of the sub-step.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..constants import Msun_g
from ..processes import accretion, angular_momentum as amom, black_holes as bh_proc, feedback, halo_structure as hs
from ..processes.budget import settle, sharing_factor
from ..processes.cooling import cooling_halo_mass_threshold
from ..processes.free_fall import free_fall_time, inverse_free_fall_time
from ..processes.star_formation import star_formation_demand
from .state import Cohorts, History, Totals
from .world import World


# ---------------------------------------------------------------------------------------------------------------
# The halo during one step
# ---------------------------------------------------------------------------------------------------------------
@dataclass
class Step:
    """The halo during one step, from node k to node j = k + 1."""
    j: int
    k: int
    dt: float                 # s
    z_mid: float
    halo_mass: np.ndarray     # g, at the start of the step
    has_halo: np.ndarray
    R_vir_cm: np.ndarray
    R_gal_cm: np.ndarray
    M_dm_gal: np.ndarray      # g, NFW dark matter inside the galaxy radius
    M_dm_nuc: np.ndarray | float   # g, inside the nuclear radius (0 if the model leaves it out)
    can_cool: np.ndarray | None   # 1.0 where the halo can cool, 0.0 where not; None when no cooling threshold


def describe_step(world: World, j: int) -> Step:
    """The halo mass, radii and enclosed dark matter for the step from node j - 1 to node j."""
    cfg, k = world.cfg, j - 1
    z, t = world.redshift, world.cosmic_time
    z_mid = 0.5 * (z[k] + z[j])
    hm = world.halo_mass[:, k]
    has_halo = hm > 0
    R_vir_cm, _ = hs.virial_radius_velocity(np.where(has_halo, hm, Msun_g), z_mid, world.halo_cosmology)
    R_gal_cm = hs.galaxy_radius(R_vir_cm, cfg.structure.n_rd, cfg.structure.lam_median)
    M_dm_gal = hs.nfw_dark_matter_mass(hm, R_gal_cm / R_vir_cm, cfg.structure.c_nfw, cfg.structure.f_b)
    M_dm_nuc = (hs.nfw_dark_matter_mass(hm, world.R_nuc_cm / R_vir_cm, cfg.structure.c_nfw, cfg.structure.f_b)
                if cfg.structure.dm_nuclear else 0.0)
    can_cool = None
    if cfg.cooling.active:
        c = cfg.cooling
        can_cool = cooling_halo_mass_threshold(hm, z_mid, world.halo_cosmology, T_vir_K=c.T_vir_K,
                            mass=None if c.mass is None else c.mass * Msun_g,
                            reionised_below_z=c.reionised_below_z, T_vir_reionised_K=c.T_vir_reionised_K, mu=c.mu)
    return Step(j=j, k=k, dt=t[j] - t[k], z_mid=z_mid, halo_mass=hm, has_halo=has_halo, R_vir_cm=R_vir_cm,
                R_gal_cm=R_gal_cm, M_dm_gal=M_dm_gal, M_dm_nuc=M_dm_nuc, can_cool=can_cool)


def black_hole_at_start(world: World, hist: History, k: int) -> np.ndarray:
    """Black hole mass at the start of the step. With a seed redshift the hole is absent before it and planted at it."""
    bh0 = hist.bh[:, k]
    seed_z = world.cfg.black_hole.seed_redshift
    if seed_z is not None:
        if world.redshift[k] > seed_z:
            bh0 = np.zeros(world.n_halos)                 # not yet planted: no accretion and no AGN wind
        elif k > 0 and world.redshift[k - 1] > seed_z:
            bh0 = world.seed_mass.copy()                  # planted at the start of this step
    return bh0


# ---------------------------------------------------------------------------------------------------------------
# 1. Accretion onto the halo
# ---------------------------------------------------------------------------------------------------------------
def accrete(world: World, step: Step, hist: History, totals: Totals) -> np.ndarray:
    """Baryons delivered to the halo in this step (g); records the inflow rate and the running totals."""
    cfg = world.cfg
    tabulated = None if world.tabulated_growth_rate is None else world.tabulated_growth_rate[:, step.k]
    growth_rate, gained, clipped = accretion.halo_growth_this_step(
        step.halo_mass, world.halo_mass[:, step.j], step.dt, cfg.accretion.inflow, tabulated)
    totals.halo_gain += gained
    totals.halo_clipped += clipped
    a = cfg.accretion
    zeta_cold = accretion.cold_mode_fraction(
        step.halo_mass, growth_rate, step.z_mid, hot_halo=a.hot_halo, M_hot=a.M_hot, phi_coldhot=a.phi_coldhot,
        correa18_options=a.hot_halo_options, cosmology=world.halo_cosmology)
    inflow_rate = accretion.baryon_inflow_rate(step.halo_mass, growth_rate, step.z_mid, cfg.structure.f_b, zeta_cold)
    hist.mdot_in[:, step.j] = inflow_rate
    fresh = inflow_rate * step.dt
    totals.inflow += fresh
    return fresh


# ---------------------------------------------------------------------------------------------------------------
# 2. Capture in the galaxy
# ---------------------------------------------------------------------------------------------------------------
def capture_in_galaxy(world: World, step: Step, hist: History, cohorts: Cohorts, fresh: np.ndarray, bh0, gn0, gg0, sn0, sg0):
    """
    The cohort that arrived this step: the fraction with j below the galaxy threshold is captured, the rest is unavailable.
    A fraction f_deliv of the captured gas is passed straight to the nucleus. Returns that prompt delivery (g).
    """
    s, k = world.cfg.structure, step.k
    cohorts.ln_jmed[:, k] = amom.ln_median_j(step.halo_mass, step.z_mid, s.lam_median, world.halo_cosmology)
    ln_j_gal = amom.ln_j_threshold(step.M_dm_gal + bh0 + gn0 + gg0 + sn0 + sg0, step.R_gal_cm, step.has_halo)
    f_gal = amom.captured_fraction(ln_j_gal, cohorts.ln_jmed[:, k], s.sigma_lnj, step.has_halo)
    cohorts.m[:, k] = fresh * f_gal
    direct = s.f_deliv * cohorts.m[:, k]
    cohorts.m[:, k] -= direct
    cohorts.F_up[:, k] = f_gal
    hist.gas_un[:, step.j] = hist.gas_un[:, k] + fresh * (1.0 - f_gal)
    return direct


# ---------------------------------------------------------------------------------------------------------------
# 3. Transfer to the nucleus
# ---------------------------------------------------------------------------------------------------------------
def transfer_to_nucleus(world: World, step: Step, hist: History, cohorts: Cohorts, direct, bh0, gn0, sn0):
    """Move the galaxy gas that now has low enough j to the nucleus. Returns the nuclear gas after the transfer (g)."""
    s, k = world.cfg.structure, step.k
    ln_j_nuc = amom.ln_j_threshold(step.M_dm_nuc + bh0 + gn0 + sn0, world.R_nuc_cm, step.has_halo)
    moved = amom.nuclear_transfer(cohorts.m, cohorts.ln_jmed, cohorts.F_up, cohorts.F_cur, cohorts.cut,
                                  ln_j_nuc, s.sigma_lnj, k + 1) + direct
    hist.transfer_nuc[:, step.j] = moved
    return gn0 + moved


# ---------------------------------------------------------------------------------------------------------------
# 4. Consumption and feedback
# ---------------------------------------------------------------------------------------------------------------
@dataclass
class Gas:
    """The reservoirs that change within a step."""
    gal: np.ndarray
    nuc: np.ndarray
    stars_gal: np.ndarray
    stars_nuc: np.ndarray
    bh: np.ndarray


@dataclass
class StepTotals:
    """What the sub-steps of one step add up to."""
    n_halos: int

    def __post_init__(self):
        z = lambda: np.zeros(self.n_halos)
        b = lambda: np.zeros(self.n_halos, dtype=bool)
        self.bh_growth, self.sf_nuc, self.sf_gal = z(), z(), z()
        self.wind_demand, self.wind_agn, self.wind_sn, self.wind_taken, self.wind_lost = z(), z(), z(), z(), z()
        self.supply = z()                                   # mean black hole supply over the sub-steps
        self.t_ff_nuc = self.t_ff_gal = None                # free-fall times at the start of the step
        self.limited_nuc, self.limited_gal, self.wind_capped = b(), b(), b()


def advance_substep(world: World, step: Step, cohorts: Cohorts, gas: Gas, dts: float, tot: StepTotals) -> Gas:
    """
    One sub-step of length dts: the gas is used, then the winds remove gas. Returns the reservoirs afterwards.

    a. free-fall times from the mass enclosed in the nuclear and galaxy radii;
    b. what the black hole and the star formation of each reservoir would take (the demands);
    c. if a reservoir cannot meet its demands they are all reduced by the same factor;
    d. winds, driven by what was actually formed and accreted, take gas from both reservoirs in proportion to their mass.
    """
    cfg, k = world.cfg, step.k
    bh_cfg, fb = cfg.black_hole, cfg.feedback

    # a. free-fall times
    t_ff_nuc = free_fall_time(step.M_dm_nuc + gas.bh + gas.nuc + gas.stars_nuc, world.R_nuc_cm)
    t_ff_gal = free_fall_time(step.M_dm_gal + gas.bh + gas.gal + gas.nuc + gas.stars_nuc + gas.stars_gal, step.R_gal_cm)
    if tot.t_ff_nuc is None:
        tot.t_ff_nuc, tot.t_ff_gal = t_ff_nuc, t_ff_gal

    # b. demands
    if bh_cfg.feeding == "eta":
        supply = bh_proc.free_fall_supply(gas.nuc, inverse_free_fall_time(t_ff_nuc), bh_cfg.eta_acc)
    else:
        supply = bh_proc.torque_supply_rate(gas.nuc, gas.stars_nuc, gas.bh, world.R_nuc_cm, bh_cfg.eps_T,
                                            bh_cfg.torque_f_d, world.epsilon)
    if step.can_cool is not None:
        supply = supply * step.can_cool
    tot.supply += supply / cfg.numerics.n_sub
    bh_demand = bh_proc.strict_eddington_step(gas.bh, supply, world.kappa_edd, dts) - gas.bh
    sf_nuc_demand = star_formation_demand(gas.nuc, t_ff_nuc, cfg.star_formation.epsilon_sf, dts)
    sf_gal_demand = star_formation_demand(gas.gal, t_ff_gal, cfg.star_formation.epsilon_sf, dts)
    if step.can_cool is not None:
        sf_nuc_demand, sf_gal_demand = sf_nuc_demand * step.can_cool, sf_gal_demand * step.can_cool

    # c. each reservoir meets its demands, or all of them in the same proportion
    share_nuc = sharing_factor(bh_demand + sf_nuc_demand, gas.nuc)
    share_gal = sharing_factor(sf_gal_demand, gas.gal)
    tot.limited_nuc |= share_nuc < 1.0
    tot.limited_gal |= share_gal < 1.0
    bh_growth, sf_nuc, sf_gal = bh_demand * share_nuc, sf_nuc_demand * share_nuc, sf_gal_demand * share_gal
    tot.bh_growth += bh_growth
    tot.sf_nuc += sf_nuc
    tot.sf_gal += sf_gal
    new_bh, new_stars_nuc, new_stars_gal = gas.bh + bh_growth, gas.stars_nuc + sf_nuc, gas.stars_gal + sf_gal
    nuc = settle(gas.nuc - bh_growth - sf_nuc, gas.nuc, "nuclear gas")
    gal = settle(gas.gal - sf_gal, gas.gal, "galaxy gas")
    cohorts.m[:, :k + 1] *= np.where(gas.gal > 0, gal / np.where(gas.gal > 0, gas.gal, 1.0), 1.0)[:, None]

    # torque feeding can leave inflow that the hole does not keep: ignore it, lose it or return it to the galaxy
    unretained = bh_proc.unretained_gas(bh_growth, nuc, bh_cfg.feeding, bh_cfg.torque_unretained, bh_cfg.torque_retention)
    nuc = nuc - unretained
    if bh_cfg.torque_unretained == "return":
        gal = gal + unretained
        lost = np.zeros(world.n_halos)
    else:
        lost = unretained

    # d. winds
    wind_agn = feedback.agn_wind_mass(bh_growth / dts, step.halo_mass, step.z_mid, dts, cosmology=world.cosmology,
                                      epsilon=world.epsilon, f_mom=fb.f_mom, mode=fb.agn_wind, eps_w=fb.eps_w)
    wind_sn = feedback.sn_wind_mass(fb.eta_sn_scale, step.z_mid, step.halo_mass, sf_nuc + sf_gal)
    wind = wind_agn + wind_sn
    take, keep, share, capped = feedback.take_from_gas(wind, gal, nuc)
    tot.wind_capped |= capped
    cohorts.m[:, :k + 1] *= keep[:, None]
    tot.wind_demand += wind
    tot.wind_agn += wind_agn * share
    tot.wind_sn += wind_sn * share
    tot.wind_taken += take
    tot.wind_lost += lost
    return Gas(gal=gal * keep, nuc=nuc * keep, stars_gal=new_stars_gal, stars_nuc=new_stars_nuc, bh=new_bh)
