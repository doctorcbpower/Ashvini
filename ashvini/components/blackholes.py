import bisect
import numpy as np

from ..config import resolve
from . import black_hole_pznk11 as bh_growth
from . import black_hole_slimdisk as bh_slimdisk
from ..processes.black_holes import strict_eddington_step
from ..processes.feedback import coupling_switch as _coupling_switch
from ..processes.spin import epsilon_from_spin
from .delay import delay_lookback_index


def coupling_switch(bh_mass, m_sigma_mass, cfg=None):
    """processes.feedback.coupling_switch with the width of cfg.bh.sigma_feedback."""
    return _coupling_switch(bh_mass, m_sigma_mass, resolve(cfg).bh.sigma_feedback.transition_width)


def agn_wind_mass_rate(bh_growth_rate, bh_mass=None, halo_mass=None, redshift=None, cfg=None):
    """
    Gas mass the AGN wind of the grid integrator ejects per unit time, eta_agn_eff Mdot_BH.

    With black_holes.sigma_feedback.enabled, eta_agn_eff is eta_agn times coupling_switch(M_BH, M_sigma(halo_mass, redshift)), and
    bh_mass, halo_mass and redshift are required: the values frozen at the middle of the step, like every other coefficient, since
    letting eta_agn_eff follow M_BH within the step would make the gas equation non-linear and break the closed-form step. With it
    off (the default) eta_agn_eff = eta_agn and the other arguments are unused.

    With black_holes.wind_model "msigma_energy" the rate is eta_agn Mdot_BH below M_sigma and the King (2003) energy-driven
    2 epsilon_f c^2 / sigma^2 Mdot_BH above it, joined by the same coupling_switch. It needs the same three arguments.
    """
    bh = resolve(cfg).bh
    if bh.wind_model == "msigma_energy":
        m_sigma = bh_growth.m_sigma(bh_growth.velocity_dispersion(halo_mass, redshift), cfg)
        above = coupling_switch(bh_mass, m_sigma, cfg)
        energy = bh_slimdisk.king_agn_wind_rate(bh_growth_rate, halo_mass=halo_mass, redshift=redshift, epsilon_f=bh.epsilon_f)
        return above * energy + (1.0 - above) * bh.eta_agn * bh_growth_rate
    if not bh.sigma_feedback.enabled:
        return bh.eta_agn * bh_growth_rate
    sigma = bh_growth.velocity_dispersion(halo_mass, redshift)
    eta_agn_eff = bh.eta_agn * coupling_switch(bh_mass, bh_growth.m_sigma(sigma, cfg), cfg)
    return eta_agn_eff * bh_growth_rate


class _BlackHole:
    """
    Seeding, growth and AGN wind of the central black hole, one step at a time. A subclass sets the growth
    law in `grow`; `step` does the seeding, then the growth, then the (possibly delayed) wind. The AGN wind
    mirrors the supernova delay: cfg.bh.feedback_delay_time (0 = instantaneous).
    """

    def __init__(self, cfg, config, cosmic_time, n_halos):
        self.cfg = cfg
        self.config = config  # the explicit Config, or None
        self.growth_cap = cfg.bh.sigma_feedback.growth_cap_enabled
        self.agn_delay_idx = delay_lookback_index(cosmic_time, cfg.bh.feedback_delay_time)
        self.growth_rate_history = np.zeros((n_halos, len(cosmic_time)))
        self.n_halos = n_halos

    def seed(self, hm_prev, z_prev, gas_metallicity_prev, bh_mass_prev_col):
        newly_seeded, seed_mass = bh_growth.seeding_mask_and_mass(
            hm_prev, z_prev, gas_metallicity_prev, bh_mass_prev_col > 0, cfg=self.cfg
        )
        return np.where(newly_seeded, seed_mass, bh_mass_prev_col)

    def limit_to_gas(self, bh_prev, bh_new, gas_available):
        """The new mass when at most gas_available (Msun) can be accreted over the interval. The base class applies no limit."""
        return bh_new

    def delayed_growth_rate(self, j):
        if self.agn_delay_idx[j] >= 0:
            return self.growth_rate_history[:, self.agn_delay_idx[j]]
        return np.zeros(self.n_halos)

    def advance(self, dt, z_prev, z_mid, hm_prev, gm_prev, sm_prev, gas_metallicity_prev, bh_mass_prev_col, supply_rate=0.0):
        """
        Seed, then grow over dt, from the state at the start of the interval. Returns (bh_new, growth_rate, mid): the new mass, the
        accretion rate (Msun/Gyr, this interval's own, whatever delay the wind has) and the mid-interval mass the wind uses.
        The gas available is that in the reservoir at the start plus what arrives at supply_rate (Msun/Gyr) over the interval.
        Both the grid and the event integrator use this.
        """
        bh_prev = self.seed(hm_prev, z_prev, gas_metallicity_prev, bh_mass_prev_col)
        bh_new, mid = self.grow(dt, z_mid, hm_prev, gm_prev, sm_prev, bh_prev)
        bh_new = self.limit_to_gas(bh_prev, np.maximum(bh_new, 0.0), np.maximum(gm_prev + supply_rate * dt, 0.0))
        # Instantaneous: this step's own accretion, always -- the mass leaves the gas reservoir when
        # it is actually accreted, regardless of whether the *wind* it powers is delayed.
        return bh_new, (bh_new - bh_prev) / dt, mid

    def step(self, j, dt, z_prev, z_mid, hm_prev, gm_prev, sm_prev, gas_metallicity_prev, bh_mass_prev_col, supply_rate=0.0):
        """Grid step j. Returns (bh_mass_new, bh_accretion_rate, agn_wind_rate), the rates in Msun/Gyr."""
        bh_new, growth_rate, mid = self.advance(dt, z_prev, z_mid, hm_prev, gm_prev, sm_prev, gas_metallicity_prev, bh_mass_prev_col,
                                                supply_rate)
        self.growth_rate_history[:, j] = growth_rate
        wind = self.wind(self.delayed_growth_rate(j), mid, z_mid, hm_prev)
        return bh_new, growth_rate, wind


class PZNK11BlackHole(_BlackHole):
    """
    Gas-supply-limited growth with an Eddington cap (Pacucci et al 2015 / PZNK11): dM_BH/dt =
    min(eps_BH/t_ff * M_gas, kappa_edd*M_BH), optionally capped at the M-sigma ceiling
    (cfg.bh.sigma_feedback.growth_cap_enabled), with the wind from agn_wind_mass_rate below.
    """

    def __init__(self, cfg, config, cosmic_time, n_halos):
        super().__init__(cfg, config, cosmic_time, n_halos)
        self.efficiency = cfg.bh.efficiency
        self.kappa_edd = bh_growth.EDDINGTON_RATE_PER_UNIT_MASS * cfg.bh.eddington_multiplier

    def grow(self, dt, z_mid, hm_prev, gm_prev, sm_prev, bh_prev):
        A_bh = (self.efficiency / bh_growth.time_freefall(z_mid)) * gm_prev
        grown = strict_eddington_step(bh_prev, A_bh, self.kappa_edd, dt)
        # The growth step is monotonically non-decreasing in y0, so clipping to the ceiling is exactly a
        # "freeze once M_BH reaches the ceiling" ODE, and lets a capped BH resume if the ceiling rises.
        if self.growth_cap:
            grown = np.minimum(grown, bh_growth.growth_ceiling(hm_prev, z_mid, self.cfg))
        # Step-midpoint M_BH, for the wind's optional M-sigma self-regulation coupling only (see
        # reference/solve_ivp.update_gas_reservoir's bh_mass_for_wind docstring).
        mid = strict_eddington_step(bh_prev, A_bh, self.kappa_edd, 0.5 * dt)
        if self.growth_cap:
            mid = np.minimum(mid, bh_growth.growth_ceiling(hm_prev, z_mid, self.cfg))
        return grown, mid

    def wind(self, growth_rate, bh_mass_mid, z_mid, hm_prev):
        return agn_wind_mass_rate(
            growth_rate, bh_mass=bh_mass_mid, halo_mass=hm_prev, redshift=z_mid,
            **({} if self.config is None else {"cfg": self.config}),
        )


class SlimDiscBlackHole(_BlackHole):
    """
    2026-paper alternative: enclosed-mass free-fall supply, graded r_crit slim-disc cap and King (2003)
    energy-driven feedback (black_hole_slimdisk.py). No PZNK11 growth-ceiling analogue exists.
    The supply is frozen at the gas present at the start of the interval, so growth is limited to the gas available in it.
    Per-call overrides of a_star/epsilon/r_crit/epsilon_f/eta_acc take priority over cfg.bh.slimdisk.
    """

    def __init__(self, cfg, config, cosmic_time, n_halos, a_star=None, epsilon=None,
                 r_crit=None, epsilon_f=None, eta_acc=None):
        super().__init__(cfg, config, cosmic_time, n_halos)
        slim = cfg.bh.slimdisk
        self.slim = slim
        self.r_crit = r_crit if r_crit is not None else slim.r_crit
        self.epsilon_f = epsilon_f if epsilon_f is not None else slim.epsilon_f
        self.eta_acc = eta_acc if eta_acc is not None else slim.eta_acc
        if epsilon is not None:
            self.kappa_edd = bh_slimdisk.eddington_rate_std_per_unit_mass(epsilon)
        else:
            self.kappa_edd = bh_slimdisk.eddington_rate_std_per_unit_mass(
                epsilon_from_spin(a_star if a_star is not None else slim.a_star)
            )

    def grow(self, dt, z_mid, hm_prev, gm_prev, sm_prev, bh_prev):
        A_bh = bh_slimdisk.nuclear_accretion_rate(
            gm_prev, bh_prev, sm_prev, eta_acc=self.eta_acc,
            R_nuc_pc=self.slim.R_nuc_pc, compaction_boost=self.slim.compaction_boost,
        )
        return bh_slimdisk.bh_growth_step_slimdisk(bh_prev, A_bh, self.kappa_edd, self.r_crit, dt), None

    def limit_to_gas(self, bh_prev, bh_new, gas_available):
        return np.minimum(bh_new, bh_prev + gas_available)

    def wind(self, growth_rate, bh_mass_mid, z_mid, hm_prev):
        return bh_slimdisk.king_agn_wind_rate(
            growth_rate, halo_mass=hm_prev, redshift=z_mid, epsilon_f=self.epsilon_f
        )


def make_black_hole(growth_model, cfg, config, cosmic_time, n_halos, **slimdisk_overrides):
    """The black hole component for cfg.bh.growth_model (or the given override)."""
    if growth_model == "hobbs_slimdisk":
        return SlimDiscBlackHole(cfg, config, cosmic_time, n_halos, **slimdisk_overrides)
    return PZNK11BlackHole(cfg, config, cosmic_time, n_halos)


class EventBlackHole:
    """
    The black hole of the event integrator: the same seeding, growth and AGN wind as the grid integrator's (it uses the same
    component, ``advance`` and ``wind``), applied over each substep between explosions.

    The substeps are irregular, so the delayed AGN wind (cfg.bh.feedback_delay_time) looks up the accretion rate of the most recent
    substep that ended at least one delay ago, the same rule as the grid's lookback by node; with no delay it is the substep's own.
    The history belongs to one halo, so it is kept on the halo's reservoirs (``res.bh_times``, ``res.bh_rates``), not here.
    """

    def __init__(self, core, delay_gyr):
        self.core, self.delay = core, delay_gyr

    def step(self, res, t_a, t_b, z_prev, z_mid, hm, gm, sm, gas_metals, supply_rate=0.0):
        """Returns (bh_mass_new, bh_accretion_rate, agn_wind_rate) for the substep t_a to t_b, the rates in Msun/Gyr."""
        one = lambda x: np.atleast_1d(np.asarray(x, dtype=float))
        gas_metallicity = gas_metals / gm if gm > 0 else 0.0
        bh_new, rate, mid = self.core.advance(t_b - t_a, one(z_prev), one(z_mid), one(hm), one(gm), one(sm),
                                              one(gas_metallicity), one(res.bh), supply_rate)
        rate = float(rate[0])
        res.bh_times.append(t_b)
        res.bh_rates.append(rate)
        k = bisect.bisect_right(res.bh_times, t_b - self.delay) - 1       # the history is a list that grows each substep: no array conversion
        delayed = res.bh_rates[k] if k >= 0 else 0.0
        wind = self.core.wind(one(delayed), None if mid is None else mid, one(z_mid), one(hm))
        return float(bh_new[0]), rate, float(wind[0])


def make_event_black_hole(growth_model, cfg, config, **slimdisk_overrides):
    """The black hole for the event integrator, with the growth model of cfg.bh.growth_model (or the given override)."""
    core = make_black_hole(growth_model, cfg, config, np.array([0.0, 1.0]), 1, **slimdisk_overrides)
    return EventBlackHole(core, cfg.bh.feedback_delay_time)
