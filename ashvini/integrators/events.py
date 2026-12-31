"""
The event integrator: follows individual supernovae, one halo at a time. Between explosions the gas is advanced exactly (a linear ODE
in closed form); each explosion is processed at its own time, with the halo's escape speed then, and removes at most the gas then
present. Its counterpart for a whole forest on the merger-tree grid is integrators/grid.py; the two share their processes
(integrators/steps.py) and differ in the clock (this file's `evolve`) and in the feedback (discrete explosions here, a continuous wind
there).

The chain of one substep (see ashvini.integrators.chain; each slot is described in integrators/steps.py):
  supply          halo growth f_b * max(M_h(t_b) - M_h(t_a), 0), UV suppression (equilibrium form of Okamoto et al 2008, as in
                  Stochastic_Occupation), inflow lag, stored explosion energy
  star_formation  the star formation coefficient
  star_formation_threshold   no stars below the cooling threshold, or with no gas (this integrator only)
  black_hole      seed, grow, AGN wind (the grid integrator's component)
  feedback        none between explosions
  gas_and_stars   advance the gas, form the stars
  metals, dust    chemistry
  floors          non-negative masses
  explosion_sampling   the stars formed will explode: sample when, and queue the explosions (this integrator only)

The chain of one explosion (integrators/explosions.py), which is this integrator's feedback: the return of recycled gas, the yields of
metals and dust, dust destruction, the wind (limited at the gas present), removal, recycling, stored energy, ejection.

Optional, all off by default (Config section `events`): the cooling threshold for star formation, inflow lag, recycling, stored explosion
energy, reachable gas fraction, change of coupling above a halo mass, wind travel time. Black holes form where the seeding channels of
Config section `bh` say so.

Edit the chains on the integrator: ``integrator.substep_chain`` and ``integrator.explosion_chain``.

Times are in Gyr, masses in Msun.
"""
import heapq

import numpy as np

from ..processes import halo as halo_scales
from .. import utils
from .chain import Chain, Frame
from .explosions import DustDestruction, Eject, HaloAtExplosion, RecyclingReturn, RecyclingSchedule, Removal, StoredEnergy, Wind, Yields
from .reservoirs import Reservoirs
from .steps import Dust, EventBlackHoleStep, EventFeedback, EventSupply, ExplosionSampling, Floors, GasAndStars, Metals, StarFormation, StarFormationThreshold, start_interval
from ..config import resolve
from ..constants import Gyr_s, Msun_g
from ..processes.reionization import mu_c, s as uv_shape
from ..components.blackholes import make_event_black_hole
from ..components.chemistry import MetalsAndDust
from ..components.ode import exact_substep  # noqa: F401  (re-exported: tests and older code import it from here)
from ..components.wind_model import make_wind_model
from ..components.disc import make_star_formation
from ..components.inflow import CosmicInflow, smoothing_time
from ..processes.imf import sn_per_msun
from .samplers import make_sampler
from ..processes.star_formation import time_freefall
from ..state import State
from ..trees.trajectory import HaloHistory

_GL_X, _GL_W = np.polynomial.legendre.leggauss(16)
MYR_GYR = 1.0e-3


_SUPPLY_TABLES = {}        # cumulative supply tables by history, see EventIntegrator._cumulative_supply
_Reservoirs = Reservoirs        # the name the tests and older code use


class EventIntegrator:
    def __init__(self, config=None, sampler="smooth", seed=None, sampler_kwargs=None,
                 sf_dt_max_myr=1.0, step_cap_factor=0.1, growth_model=None, integrated_supply=False,
                 supply_table_intervals=40000, **slimdisk_overrides):
        self.config = config
        self.cfg = cfg = resolve(config)
        if self.cfg.disc.enabled and self.cfg.disc.star_formation_law == "molecular":
            raise NotImplementedError("the molecular star formation law: grid integrator only")
        self.sampler_kind, self.seed = sampler, seed
        self.sampler_kwargs = sampler_kwargs or {}
        self.sf_dt_max = sf_dt_max_myr * MYR_GYR
        self.integrated_supply, self.supply_table_intervals = integrated_supply, supply_table_intervals   # integrated_supply=False: the suppression at each substep's start
        self.step_cap_factor = step_cap_factor
        self.star_formation = make_star_formation(cfg)
        if cfg.sn.wind_model == "stellar_mass":
            raise ValueError("supernova.wind_model 'stellar_mass' is implemented for the grid integrator only.")
        self.wind_model = make_wind_model(cfg)
        self.inflow = CosmicInflow(cfg)      # the grid integrator's inflow: the same UV suppression and factors
        self.nu_SN = sn_per_msun(cfg.sn)
        self.f_b = utils.Omega_b / utils.Omega_m
        self.Z_IGM = cfg.metals.Z_IGM_Zsun * _z_sun()
        self.yield_Z_per_sn = cfg.metals.Z_yield / self.nu_SN       # Msun of metals per whole supernova
        self.yield_dust_per_sn = cfg.dust.dust_yield / self.nu_SN
        self.chemistry = MetalsAndDust(cfg)
        self.growth_model = growth_model if growth_model is not None else cfg.bh.growth_model
        self.black_hole = make_event_black_hole(self.growth_model, cfg, config, **slimdisk_overrides)
        self.substep_chain, self.explosion_chain = self.build_chains()

    def build_chains(self):
        """
        The two chains of an event run, each a `ashvini.integrators.chain.Chain`; edit them on the integrator (``integrator.substep_chain.replace(...)``).

        substep   the slots of integrators/steps.py (shared with the grid integrator) plus ``history, res, sampler, t_a, t_b, supply``
        explosion Frame: ``history, res, t_sn, mass, weight, ret, ret_Z, ret_d, eject``; set by the processes:
                  ``z, M_h, v_esc, wanted, removed, lost_Z, lost_d``
        """
        chemistry, ev = self.chemistry, self.cfg.events
        substep = Chain([EventSupply(self), StarFormation(self.star_formation), StarFormationThreshold(self), EventBlackHoleStep(self.black_hole), EventFeedback(),
                         GasAndStars(signed=ev.linear_signed, return_fraction=self.cfg.sf.return_fraction, limit=ev.clip_reservoir), Metals(chemistry), Dust(chemistry),
                         Floors(zero_without_gas=False, floor_gas_and_stars=ev.clip_reservoir and not ev.linear_signed), ExplosionSampling(signed=ev.linear_signed, return_fraction=self.cfg.sf.return_fraction)])
        explosion = Chain([RecyclingReturn(), HaloAtExplosion(), Yields(self), DustDestruction(self), Wind(self),
                           Removal(self), RecyclingSchedule(self), StoredEnergy(self), Eject()])
        return substep, explosion

    # --- pieces -------------------------------------------------------------------------------------

    def can_form_stars(self, history, t):
        """
        Whether gas can form stars at time t: the halo has reached the mass (events.cooling_mass) or virial temperature
        (events.cooling_T_vir_K) at which it cools, and, below events.reionised_below_z, also events.cooling_T_vir_reionised_K (the
        temperature below which reionisation keeps gas from cooling). With no threshold configured, gas can always form stars. To try another condition, assign a function of (history, t) returning True or False to `can_form_stars`.
        """
        ev = self.cfg.events
        if ev.cooling_mass is None and ev.cooling_T_vir_K is None and ev.reionised_below_z is None:
            return True
        M, z = history.mass_at_t(t), history.z_at_t(t)
        if ev.cooling_mass is not None:
            can_cool = M >= ev.cooling_mass
        elif ev.cooling_T_vir_K is not None:
            can_cool = bool(halo_scales.T_vir_K(M, z) >= ev.cooling_T_vir_K)
        else:
            can_cool = True
        if ev.reionised_below_z is not None and z < ev.reionised_below_z:
            can_cool = can_cool and bool(halo_scales.T_vir_K(M, z) >= ev.cooling_T_vir_reionised_K)
        return can_cool

    def lag_and_bank(self, history, res, t_a, dt, supply):
        """What reaches the reservoir in [t_a, t_a + dt] of the supply `supply` that arrives at the halo."""
        ev = self.cfg.events
        M_a = history.mass_at_t(t_a)
        if ev.inflow_delay_in_crossing_times > 0.0 and M_a > 0.0:
            # a first-order store with delay tau = (number of crossing times) * r_vir / v_esc, solved exactly over the substep
            z_a = history.z_at_t(t_a)
            tau = ev.inflow_delay_in_crossing_times * halo_scales.r_vir_cm(M_a, z_a) / history.v_esc_at_t(t_a) / Gyr_s
            stored = res.in_transit * np.exp(-dt / tau) + supply * (tau / dt) * (-np.expm1(-dt / tau))
            supply, res.in_transit = res.in_transit + supply - stored, stored
        if ev.stored_energy_loss_time_myr is not None and M_a > 0.0:
            v_esc = history.v_esc_at_t(t_a)
            if np.isfinite(ev.stored_energy_loss_time_myr):
                res.bank *= np.exp(-dt / (ev.stored_energy_loss_time_myr * MYR_GYR))
            if res.bank > 0.0 and supply > 0.0:
                removed = min(supply, 2.0 * res.bank / v_esc ** 2 / Msun_g)    # gas the stored energy can unbind
                res.bank -= 0.5 * removed * Msun_g * v_esc ** 2
                res.ejected += removed
                supply -= removed
        return supply

    def _cumulative_supply(self, history):
        """Gas supplied to the halo up to each time of a fine grid, with the reionisation suppression taken at the middle of each interval.

        The halo mass is a step function at mergers, so the suppression factor of a substep evaluated at its start does not give a supply that
        is the same for every partition of the interval: it depends on where the substep edges fall. Reading every substep from one table
        built once per history removes that dependence (the supply received then agrees between the smooth and stochastic runs to rounding).
        """
        rei = self.cfg.reion
        key = (self.f_b, rei.z_reion, rei.gamma, rei.omega, self.supply_table_intervals, history.z.tobytes(), history.M.tobytes())
        cache = _SUPPLY_TABLES.get(key)             # one table serves every realisation of the same history
        if cache is None:
            t = np.linspace(history.t_min, history.t_max, self.supply_table_intervals + 1)
            M = np.array([history.mass_at_t(x) for x in t])
            tm = 0.5 * (t[1:] + t[:-1])
            f_ret = np.array([float(uv_shape(mu_c(history.z_at_t(x), history.mass_at_t(x), rei.z_reion, rei.gamma), rei.omega)) if history.mass_at_t(x) > 0 and history.z_at_t(x) <= 10 else 1.0
                              for x in tm])
            cache = (key, t, np.concatenate(([0.0], np.cumsum(self.f_b * f_ret * np.maximum(np.diff(M), 0.0)))), M, f_ret)
            if len(_SUPPLY_TABLES) >= 8:
                _SUPPLY_TABLES.pop(next(iter(_SUPPLY_TABLES)))
            _SUPPLY_TABLES[key] = cache
        return cache

    def _supplied(self, table, history, t):
        """Gas supplied up to time t. The growth since the last table time is taken from the halo mass at t itself: interpolating
        the cumulative supply would spread a merger's step over a table interval, so that an evolution starting on the step, with
        its gas already in the reservoir, would receive part of it again."""
        _, times, cum, M, f_ret = table
        j = min(max(int(np.searchsorted(times, t, side="right")) - 1, 0), len(f_ret) - 1)
        return float(cum[j] + self.f_b * f_ret[j] * max(history.mass_at_t(t) - M[j], 0.0))

    def supply(self, history, t_a, t_b, res=None):
        """
        Gas mass entering the reservoir during [t_a, t_b]: the mass the halo gains, smoothed as in the grid integrator (through the
        store ``res.unsmoothed``), then CosmicInflow.suppressed_rate at t_a. With no smoothing, the equilibrium UV form and no other
        factor this is f_b times the suppression times the mass gained, and ``integrated_supply`` applies.
        """
        cfg = self.cfg
        acc, rei = cfg.accretion, cfg.reion
        M_a, M_b = history.mass_at_t(t_a), history.mass_at_t(t_b)
        dt = t_b - t_a
        plain = (acc.smoothing_t_dyn == 0 and acc.preventive_factor == 1.0 and acc.hot_mass_Msun is None
                 and not (rei.UVB_enabled and rei.form != "equilibrium"))
        if plain and rei.UVB_enabled and self.integrated_supply:
            table = self._cumulative_supply(history)
            return self._supplied(table, history, t_b) - self._supplied(table, history, t_a)
        grown = max(M_b - M_a, 0.0)
        z_a = history.z_at_t(t_a)
        if acc.smoothing_t_dyn > 0 and res is not None and dt > 0:
            # processes.accretion.smoothed_rate, one substep at a time
            tau = float(smoothing_time(z_a, cfg))
            kept = np.exp(-dt / tau)
            stored = res.unsmoothed * kept + grown / dt * tau * (1.0 - kept)
            grown, res.unsmoothed = res.unsmoothed + grown - stored, stored
        if dt <= 0.0:
            return 0.0
        rate = self.inflow.suppressed_rate(np.array([z_a]), np.array([M_a]), np.array([grown / dt]))
        return float(np.ravel(rate)[0]) * dt

    def _initial_store(self, history, redshift, cosmic_time, halo_mass):
        """The smoothing store at the start, full at the growth rate of the first interval, as in smoothed_rate."""
        if self.cfg.accretion.smoothing_t_dyn == 0 or len(cosmic_time) < 2 or halo_mass[0] <= 0 or cosmic_time[1] <= cosmic_time[0]:
            return 0.0
        rate = max(halo_mass[1] - halo_mass[0], 0.0) / (cosmic_time[1] - cosmic_time[0])
        return float(rate * smoothing_time(redshift[0], self.cfg))

    def advance(self, history, res, rng_sampler, t_a, t_b):
        """Advance from t_a to t_b with no explosion in between (see module docstring): the substep chain."""
        dt = t_b - t_a
        if dt > 0.0:
            f = Frame(history=history, res=res, sampler=rng_sampler, t_a=t_a, t_b=t_b, dt=dt,
                      z=history.z_at_t(t_a), halo_mass=history.mass_at_t(t_a),
                      bh_mass=res.bh, gas=res.gas, stars=res.stars, gas_metals=res.gas_metals, stars_metals=res.stars_metals, dust=res.dust,
                      stellar_metallicity=res.stars_metals / res.stars if res.stars > 0 else 0.0)
            start_interval(f)
            self.substep_chain(f)
            if np.any(f.agn_wind > 0) and f.gas > 0:       # what the AGN wind carried out of the halo
                gone = -np.expm1(-f.agn_wind * f.dt / f.gas)
                res.ejected += float(f.agn_wind * f.dt)
                res.metals_ejected += float(gone * f.gas_metals)
                res.dust_ejected += float(gone * f.dust)
            res.gas, res.stars, res.bh = float(f.gas_new), float(f.stars_new), float(f.bh_mass_new)
            res.gas_metals, res.stars_metals, res.dust = float(f.gas_metals_new), float(f.stars_metals_new), float(f.dust_new)
        res.t = t_b

    def explode(self, history, res, t_sn, mass, weight, ret=None, ret_Z=0.0, ret_d=0.0, eject=None):
        """One explosion at its own time; or, if `ret` is given, the return of recycled gas; or, if `eject` is given, the delivery of a delayed wind (see module docstring): the explosion chain."""
        self.explosion_chain(Frame(history=history, res=res, t_sn=t_sn, mass=mass, weight=weight,
                                   ret=ret, ret_Z=ret_Z, ret_d=ret_d, eject=eject))
        res.t = t_sn

    def evolve(self, history, res, rng_sampler, t_end):
        """Evolve a halo's reservoirs to t_end, processing every explosion at its own time."""
        while res.t < t_end - 1.0e-9 * (t_end - history.t_min + 1.0e-30):
            t_ff = time_freefall(history.z_at_t(res.t))   # Gyr
            step = min(self.step_cap_factor * t_ff, self.sf_dt_max)
            if self.cfg.disc.enabled:                  # star formation that depends on the disc can be much faster than the free-fall time
                k = float(self.star_formation.halo_rate_coefficient(history.z_at_t(res.t), history.mass_at_t(res.t), res.gas))
                if k > 0.0:
                    step = min(step, self.step_cap_factor / k)
            t_next = min(res.t + step, t_end)
            t_evt = res.next_time()
            if t_evt is not None and t_evt < t_next:
                self.advance(history, res, rng_sampler, res.t, t_evt)
                _, _, mass, weight, ret, ret_Z, ret_d, eject = heapq.heappop(res.queue)
                self.explode(history, res, t_evt, mass, weight, ret, ret_Z, ret_d, eject)
            else:
                self.advance(history, res, rng_sampler, res.t, t_next)

    # --- the run ------------------------------------------------------------------------------------

    def run(self, halo_mass, halo_mass_rate, redshift, gas_mass0=0.0, stars_mass0=0.0):
        """
        Same call as GridIntegrator.run; returns (State, cosmic_time_Gyr). halo_mass_rate is not used: the supply is
        taken from the mass history itself, which is interpolated between the nodes (trajectory.HaloHistory).
        The state is recorded at every node of the redshift grid. Haloes are evolved one after another.
        """
        halo_mass = np.atleast_2d(halo_mass)
        redshift = np.asarray(redshift, dtype=float)
        cosmic_time = utils.time_at_z(redshift)
        N, n = halo_mass.shape
        state = State.empty(N, n)
        self.explosions = np.zeros(N, dtype=int)
        self.ejected = np.zeros((N, n))
        self.returned = np.zeros((N, n))
        rng = np.random.default_rng(self.seed)
        for i in range(N):
            history = HaloHistory(halo_mass[i], redshift)
            sampler = make_sampler(self.cfg, self.sampler_kind, rng, **self.sampler_kwargs)
            res = Reservoirs(cosmic_time[0], gas_mass0, stars_mass0)
            res.gas_metals = self.Z_IGM * gas_mass0
            res.unsmoothed = self._initial_store(history, redshift, cosmic_time, halo_mass[i])
            for j in range(n):
                if j > 0:
                    self.evolve(history, res, sampler, cosmic_time[j])
                state.gas_mass[i, j] = res.gas
                state.stars_mass[i, j] = res.stars
                state.gas_metals[i, j] = res.gas_metals
                state.stars_metals[i, j] = res.stars_metals
                state.dust_mass[i, j] = res.dust
                state.bh_mass[i, j] = res.bh
                state.stellar_metallicity[i, j] = res.stars_metals / res.stars if res.stars > 0 else 0.0
                self.ejected[i, j] = res.ejected
                self.returned[i, j] = res.returned
            state.sfr[i, 1:] = np.diff(state.stars_mass[i]) / np.diff(cosmic_time)
            self.explosions[i] = res.n_explosions
        return state, cosmic_time


def _z_sun():
    from ..constants import Z_SUN
    return Z_SUN
