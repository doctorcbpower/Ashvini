"""
The event integrator's feedback: the explosion chain.

Where the grid integrator's `feedback` slot is a continuous wind driven by the lagged star formation rate (integrators/steps.py), the
event integrator's feedback is discrete: each explosion is processed at its own time, by this chain, in this order. The Frame is
``history, res, t_sn, mass, weight, ret, ret_Z, ret_d, eject``, and the processes set ``z, M_h, v_esc, wanted, removed, lost_Z, lost_d``.
An explosion event, the return of recycled gas (``ret``) and the delivery of a delayed wind (``eject``) are all run through the chain;
the processes that do not apply to an event do nothing.
"""
import numpy as np

from ..processes import halo as halo_scales
from ..chain import Process
from ..constants import Gyr_s, Msun_g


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
            kept = 1.0 - self.integ.cfg.metals.direct_loss_fraction
            f.res.gas_metals += kept * f.weight * self.integ.yield_Z_per_sn
            f.res.dust += kept * f.weight * self.integ.yield_dust_per_sn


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
        if not cfg.events.clip_reservoir:                       # diagnostic: the whole demand is taken, even from an empty reservoir
            f.removed, f.lost_Z, f.lost_d = f.wanted, 0.0, 0.0
            return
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
