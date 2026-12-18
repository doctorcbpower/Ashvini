"""
The event integrator (milestone M4 of docs/SUPERSET_DESIGN.md): follows individual supernovae. Between events a halo's gas
reservoir is advanced exactly (a linear ODE solved in closed form); each supernova is processed at its own
explosion time, with the halo's escape speed at that time, and removes at most the gas then present. It is the
event-driven counterpart of GridIntegrator for one halo at a time, and shares the star formation law, the
Ashvini mass loading, and the metal and dust yields with it (Config sections sf, sn, metals, dust).

What it does:
  supply      f_b * max(M_h(t_b) - M_h(t_a), 0) over each substep, reduced by the UV suppression
              (equilibrium form of Okamoto et al 2008, as in Stochastic_Occupation; the grid integrator uses the
              rate-dependent form of ashvini.reionization)
  star formation   dM_g/dt = S - B_sf M_g exactly over each substep (B_sf from the star formation law, evaluated
              at the start of the substep); the stars formed are M_a + S dt - M_b exactly, and are handed to the
              sampler, which returns the explosions they will produce
  explosion   wind_model.per_supernova(z, M_h, Z_star) * weight, limited at the gas present
  chemistry   metals follow the same exact substep; each explosion adds its yield of metals and dust, destroys
              dust (weight * m_swept * M_d/M_g * f_gas, at most the dust present), and carries off metals and
              dust in proportion to the gas it removes
Black holes: seeded, grown and driving an AGN wind over each substep with the grid integrator's component (components/blackholes.py), so
the seeding channels of Config section `bh` decide whether one forms. Optional, all off by default (Config section `events`):
the cooling threshold for star formation, inflow lag, recycling, stored explosion energy, reachable gas fraction, change of coupling above a halo mass, wind travel time.

The substep and the explosion are each a chain of named processes (ashvini.chain; `integrator.substep_chain`, `integrator.explosion_chain`), the same
mechanism as the grid integrator's step.

Times are in Gyr, masses in Msun.
"""
import heapq
import itertools

import numpy as np

from .. import halo as halo_scales
from .. import utils
from ..chain import Chain, Frame, Process
from .steps import Dust, Floors, GasAndStars, Metals, StarFormation, start_interval
from ..config import resolve
from ..constants import Gyr_s, Msun_g
from ..reionization_physics import mu_c, s as uv_shape
from ..components.blackholes import make_event_black_hole
from ..components.chemistry import MetalsAndDust
from ..components.wind_model import make_wind_model
from ..components.disc import make_star_formation
from ..components.star_formation import FreeFallStarFormation
from ..imf import nu_SN
from ..samplers import make_sampler
from ..state import State
from ..trajectory import HaloHistory

_GL_X, _GL_W = np.polynomial.legendre.leggauss(16)
MYR_GYR = 1.0e-3


def exact_substep(M_a, supply, k, dt):
    """
    Exact solution of dM/dt = S - k M over dt for a constant supply rate S = supply / dt. Returns (M_b, formed,
    offset): the final mass, the mass consumed by the loss term k M (= M_a + supply - M_b exactly), and the
    consumption-weighted mean time of that loss measured from the start (16-point Gauss-Legendre quadrature of
    the exact rate).
    """
    x = k * dt
    A = supply / dt / k
    B = M_a - A
    em1 = np.expm1(-x)
    M_b = A + B * (1.0 + em1)
    formed = A * x - B * em1
    nodes = 0.5 * dt * (_GL_X + 1.0)
    rate = k * (A + B * np.exp(-k * nodes))
    num, den = float(np.sum(_GL_W * nodes * rate)), float(np.sum(_GL_W * rate))
    return M_b, formed, (num / den if den > 0.0 else 0.5 * dt)


class _Reservoirs:
    """Mutable masses of one halo's baryons and the queue of pending explosions."""

    def __init__(self, t, gas, stars):
        self.t = t
        self.gas, self.stars, self.ejected, self.returned = gas, stars, 0.0, 0.0
        self.gas_metals = self.stars_metals = self.dust = 0.0
        self.metals_ejected = self.dust_ejected = self.dust_destroyed = 0.0
        self.queue, self._count = [], itertools.count()
        self.n_explosions = 0
        self.bank = 0.0               # erg, explosion energy kept for unbinding later gas (events.stored_energy_loss_time_myr)
        self.bh = 0.0                 # Msun, central black hole
        self.bh_times, self.bh_rates = [], []     # end time and accretion rate of every substep, for the delayed AGN wind
        self.in_transit = 0.0         # gas on its way to the reservoir (events.inflow_delay_in_crossing_times)

    def push(self, t, mass, weight, ret=None, ret_Z=0.0, ret_d=0.0, eject=None):
        """Queue an explosion (mass, weight); or, with `ret`, the return of that much gas (and ret_Z metals, ret_d dust); or, with `eject`, the delivery of a wind that removes that much gas."""
        heapq.heappush(self.queue, (t, next(self._count), mass, weight, ret, ret_Z, ret_d, eject))

    def next_time(self):
        return self.queue[0][0] if self.queue else None


# ---------------------------------------------------------------------------------------------------------------------
# The processes of the two things that happen in an event run. A substep (advance to the next explosion or the end of the
# interval, with no explosion in between) and an explosion are each a Chain (see ashvini.chain). The processes read and write a
# Frame and call the integrator's own methods (supply, lag_and_bank, can_form_stars), so assigning a replacement to one of those
# still works, and the arithmetic is unchanged.
# ---------------------------------------------------------------------------------------------------------------------

class Supply(Process):
    """Gas mass that reaches the reservoir: halo growth, UV suppression, then the inflow lag and the stored explosion energy."""
    name = "supply"

    def __init__(self, integ):
        self.integ = integ

    def __call__(self, f):
        supply = self.integ.supply(f.history, f.t_a, f.t_b)
        f.supply = self.integ.lag_and_bank(f.history, f.res, f.t_a, f.dt, supply)
        f.supply_rate = f.supply / f.dt


class StarFormationThreshold(Process):
    """No stars form in this substep (k = 0) while the halo is below the cooling threshold (events.cooling_T_vir_K or cooling_mass) or there is no gas; the supply just arrives."""
    name = "star_formation_threshold"

    def __init__(self, integ):
        self.integ = integ

    def __call__(self, f):
        if not self.integ.can_form_stars(f.history, f.t_a) or f.gas + f.supply <= 0.0:
            f.k = 0.0


class BlackHoleStep(Process):
    """Seed, grow and drive the AGN wind of the central black hole over the substep (the grid integrator's component, see components/blackholes.py)."""
    name = "black_hole"

    def __init__(self, black_hole):
        self.black_hole = black_hole

    def __call__(self, f):
        z_mid = f.history.z_at_t(0.5 * (f.t_a + f.t_b))
        f.bh_mass_new, f.bh_accretion, f.agn_wind = self.black_hole.step(
            f.res, f.t_a, f.t_b, f.z, z_mid, f.halo_mass, f.gas, f.stars, f.gas_metals)
        f.res.ejected += f.agn_wind * f.dt          # the AGN wind carries gas out of the halo, like an explosion's


class NoContinuousFeedback(Process):
    """No continuous wind between explosions: the feedback of the event integrator is the explosion chain, at each explosion's own time."""
    name = "feedback"

    def __call__(self, f):
        f.ML, f.wind_sfr, f.feedback_type = 0.0, 0.0, "delayed"


class ExplosionSampling(Process):
    """The stars formed in this substep will explode: sample when, and queue the explosions."""
    name = "explosion_sampling"

    def __call__(self, f):
        if f.stars_formed > 0.0:
            _, _, offset = exact_substep(f.gas, f.supply, float(f.k), f.dt)       # the consumption-weighted time of the star formation
            explosions = f.sampler.sample(f.t_a + offset, float(f.stars_formed))
            for t_sn, m, w in zip(explosions.t_gyr, explosions.mass_msun, explosions.weight):
                f.res.push(max(float(t_sn), f.t_b), float(m), float(w))


class RecyclingReturn(Process):
    """A return event: gas (and its metals and dust) that an earlier explosion removed falls back into the reservoir."""
    name = "recycling_return"

    def __call__(self, f):
        if f.ret is not None:
            res = f.res
            res.gas += f.ret
            res.returned += f.ret
            res.gas_metals += f.ret_Z
            res.metals_ejected -= f.ret_Z
            res.dust += f.ret_d
            res.dust_ejected -= f.ret_d
            f.stop = True


class HaloAtExplosion(Process):
    """The halo's redshift, mass and escape speed at the time of the explosion."""
    name = "halo_at_explosion"

    def __call__(self, f):
        f.z = f.history.z_at_t(f.t_sn)
        f.M_h = f.history.mass_at_t(f.t_sn)
        f.v_esc = f.history.v_esc_at_t(f.t_sn)


class Yields(Process):
    """The explosion's yields of metals and dust (not for the delivery of a wind that an earlier explosion fixed)."""
    name = "yields"

    def __init__(self, integ):
        self.integ = integ

    def __call__(self, f):
        if f.eject is None:
            f.res.gas_metals += f.weight * self.integ.yield_Z_per_sn
            f.res.dust += f.weight * self.integ.yield_dust_per_sn


class DustDestruction(Process):
    """Dust swept up and destroyed by the explosion, in proportion to the dust fraction of the gas."""
    name = "dust_destruction"

    def __init__(self, integ):
        self.integ = integ

    def __call__(self, f):
        res, cfg = f.res, self.integ.cfg
        if f.eject is None and res.gas > 0.0 and res.dust > 0.0:
            f_gas = 1.0 - np.exp(-((res.gas / cfg.dust.m_crit) ** cfg.dust.dust_alpha))
            destroyed = min(res.dust, f.weight * cfg.dust.m_swept * (res.dust / res.gas) * f_gas)
            res.dust -= destroyed
            res.dust_destroyed += destroyed


class Wind(Process):
    """The gas the explosion wants to remove; with a wind travel time it is fixed now and delivered later."""
    name = "wind"

    def __init__(self, integ):
        self.integ = integ

    def __call__(self, f):
        if f.eject is not None:                  # the delivery of a delayed wind: the mass was fixed at the explosion
            f.wanted = f.eject
            return
        integ, res, cfg = self.integ, f.res, self.integ.cfg
        Z_star = res.stars_metals / res.stars if res.stars > 0 else 0.0
        coupling = {}
        if cfg.events.coupling_change_mass is not None and f.M_h >= cfg.events.coupling_change_mass:
            coupling = {"eps_fb": cfg.events.eps_fb_above_change_mass}            # evaluated at the explosion time
        f.wanted = f.weight * float(integ.wind_model.per_supernova(f.z, f.M_h, Z_star, **coupling))
        res.n_explosions += 1
        if cfg.events.wind_delay_in_crossing_times > 0.0:
            tau = cfg.events.wind_delay_in_crossing_times * halo_scales.r_vir_cm(f.M_h, f.z) / f.v_esc / Gyr_s
            res.push(f.t_sn + tau, f.mass, f.weight, eject=f.wanted)
            f.stop = True


class Removal(Process):
    """The gas removed (at most the reachable fraction of what is there) and the metals and dust it carries off."""
    name = "removal"

    def __init__(self, integ):
        self.integ = integ

    def __call__(self, f):
        res, cfg = f.res, self.integ.cfg
        f.removed = min(max(res.gas, 0.0) * cfg.events.reachable_gas_fraction, f.wanted)     # an explosion reaches only part of the gas
        f.lost_Z = f.lost_d = 0.0
        if f.removed > 0.0 and res.gas > 0.0:
            fraction = min(f.removed / res.gas, 1.0)
            f.lost_Z, f.lost_d = res.gas_metals * fraction, res.dust * fraction
            res.gas_metals -= f.lost_Z
            res.dust -= f.lost_d
            res.metals_ejected += f.lost_Z
            res.dust_ejected += f.lost_d


class RecyclingSchedule(Process):
    """Schedule the return of the fraction of the removed gas, metals and dust that falls back."""
    name = "recycling_schedule"

    def __init__(self, integ):
        self.integ = integ

    def __call__(self, f):
        ev = self.integ.cfg.events
        fraction_Z = ev.recycling_fraction if ev.recycling_fraction_Z is None else ev.recycling_fraction_Z
        if (ev.recycling_fraction > 0.0 or fraction_Z > 0.0) and f.removed > 0.0:
            tau = ev.recycling_delay_in_crossing_times * halo_scales.r_vir_cm(f.M_h, f.z) / f.v_esc / Gyr_s
            f.res.push(f.t_sn + tau, 0.0, 0.0, ev.recycling_fraction * f.removed, fraction_Z * f.lost_Z, fraction_Z * f.lost_d)


class StoredEnergy(Process):
    """Energy of an explosion that found less gas than it could unbind is kept to unbind later gas."""
    name = "stored_energy"

    def __init__(self, integ):
        self.integ = integ

    def __call__(self, f):
        if self.integ.cfg.events.stored_energy_loss_time_myr is not None and f.eject is None and f.wanted > f.removed:
            f.res.bank += 0.5 * (f.wanted - f.removed) * Msun_g * f.v_esc ** 2


class Eject(Process):
    """Take the removed gas out of the reservoir."""
    name = "eject"

    def __call__(self, f):
        f.res.gas -= f.removed
        f.res.ejected += f.removed


class EventIntegrator:
    def __init__(self, config=None, sampler="smooth", seed=None, sampler_kwargs=None,
                 sf_dt_max_myr=1.0, step_cap_factor=0.1, growth_model=None, **slimdisk_overrides):
        self.config = config
        self.cfg = cfg = resolve(config)
        self.sampler_kind, self.seed = sampler, seed
        self.sampler_kwargs = sampler_kwargs or {}
        self.sf_dt_max = sf_dt_max_myr * MYR_GYR
        self.step_cap_factor = step_cap_factor
        self.star_formation = make_star_formation(cfg)
        if cfg.sn.wind_model == "stellar_mass":
            raise ValueError("supernova.wind_model 'stellar_mass' is implemented for the grid integrator only.")
        self.wind_model = make_wind_model(cfg)
        self.nu_SN = nu_SN(cfg.sn.imf, cfg.sn.m_sn_min, cfg.sn.m_sn_max)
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
        The two chains of an event run, each a `ashvini.chain.Chain`; edit them on the integrator (``integrator.substep_chain.replace(...)``).

        substep   the slots of integrators/steps.py (shared with the grid integrator) plus ``history, res, sampler, t_a, t_b, supply``
        explosion Frame: ``history, res, t_sn, mass, weight, ret, ret_Z, ret_d, eject``; set by the processes:
                  ``z, M_h, v_esc, wanted, removed, lost_Z, lost_d``
        """
        chemistry = self.chemistry
        substep = Chain([Supply(self), StarFormation(self.star_formation), StarFormationThreshold(self), BlackHoleStep(self.black_hole), NoContinuousFeedback(),
                         GasAndStars(), Metals(chemistry), Dust(chemistry), Floors(zero_without_gas=False), ExplosionSampling()])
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

    def supply(self, history, t_a, t_b):
        """Gas mass entering the reservoir during [t_a, t_b]."""
        M_a, M_b = history.mass_at_t(t_a), history.mass_at_t(t_b)
        f_ret = 1.0
        cfg = self.cfg
        if cfg.reion.UVB_enabled and M_a > 0:
            f_ret = float(uv_shape(mu_c(history.z_at_t(t_a), M_a, cfg.reion.z_reion, cfg.reion.gamma), cfg.reion.omega))
        return self.f_b * f_ret * max(M_b - M_a, 0.0)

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
            t_ff = 0.141 * utils.Hubble_time(history.z_at_t(res.t))   # Gyr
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
            res = _Reservoirs(cosmic_time[0], gas_mass0, stars_mass0)
            res.gas_metals = self.Z_IGM * gas_mass0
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
