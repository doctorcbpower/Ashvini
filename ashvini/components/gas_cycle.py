"""
Trial processes for a fuller gas cycle in the grid integrator: a hot halo that cools, an outer disc that drains, and gas returned by
stars and by the wind.

    hot = HotReservoir(n_halos)
    integrator.edit_chain = lambda chain: chain.insert_after("supply", hot).insert_after("dust", GasReturn(n_halos, 0.4, hot=hot))
"""
import numpy as np

from .. import utils
from ..config import resolve
from ..constants import Gyr_s, Msun_g
from ..cosmology import PLANCK18
from ..integrators.chain import Process
from ..processes import reionization as uv
from ..processes.cooling import cooled_mass, hot_gas_cooling_timescale
from ..processes.halo_structure import virial_radius_velocity


def halo_dynamical_time(z):
    """R_200 / V_200 = 1 / (10 H), in Gyr."""
    return 1.0 / (10.0 * utils.cosmo.H(z).to("1/Gyr").value)


def uv_baryon_fraction(halo_mass, z, mass_boost=1.0, cfg=None):
    """Okamoto et al. (2008) baryon fraction s(M / (mass_boost M_c)); 1 above z = 10."""
    g = resolve(cfg).reion
    if z > 10:
        return np.ones_like(halo_mass)
    return uv.s(np.maximum(halo_mass, 1.0) / (mass_boost * uv.M_c(z, g.z_reion, g.gamma)), g.omega)


class HotReservoir(Process):
    """Infall joins a hot halo and reaches the galaxy on max(t_cool, t_dyn)."""
    name = "hot_reservoir"

    def __init__(self, n_halos, Z_rel=0.1):
        self.hot, self.Z_rel = np.zeros(n_halos), Z_rel

    def __call__(self, f):
        self.hot += f.supply_rate * f.dt
        ok = f.halo_mass > 0
        R, V = virial_radius_velocity(np.where(ok, f.halo_mass, 1.0) * Msun_g, f.z, PLANCK18)
        t = hot_gas_cooling_timescale("cooling_time", self.hot * Msun_g, R, V, Z_rel=self.Z_rel) / Gyr_s
        cooled = np.where(ok, cooled_mass(self.hot, t, f.dt), 0.0)
        self.hot -= cooled
        f.supply_rate = cooled / f.dt


class OuterDisc(Process):
    """Cooled gas waits in an outer disc without star formation and moves inwards on n_dyn halo dynamical times."""
    name = "outer_disc"

    def __init__(self, n_halos, n_dyn):
        self.outer, self.n_dyn = np.zeros(n_halos), n_dyn

    def __call__(self, f):
        self.outer += f.supply_rate * f.dt
        moved = self.outer * -np.expm1(-f.dt / (self.n_dyn * halo_dynamical_time(f.z)))
        self.outer -= moved
        f.supply_rate = moved / f.dt


class GasReturn(Process):
    """
    Stars give back a fraction of the mass they form at once, and gas the wind ejected falls back later. Goes after "dust".

    reincorporation   "halo_mass": 1.8e11 Msun Gyr / M_h (Henriques et al. 2013); "dynamical": a halo dynamical time; None: never
    hot               a HotReservoir that the returning gas falls into instead of the disc
    uv_block          the UV background also slows the return
    uv_evaporate      the UV background removes gas already in the galaxy, on a dynamical time
    """
    name = "gas_return"

    def __init__(self, n_halos, return_fraction=0.4, reincorporation="halo_mass", hot=None, uv_block=False, uv_evaporate=False,
                 uv_mass_boost=1.0):
        self.ejected = np.zeros(n_halos)
        self.R, self.reincorporation, self.hot = return_fraction, reincorporation, hot
        self.uv_block, self.uv_evaporate, self.uv_mass_boost = uv_block, uv_evaporate, uv_mass_boost

    def __call__(self, f):
        formed = f.stars_formed
        gas = np.maximum(f.gas_new, 0.0)
        removed = np.maximum(f.gas + f.supply_rate * f.dt - formed - f.bh_accretion * f.dt - gas, 0.0)
        kept = uv_baryon_fraction(f.halo_mass, f.z, self.uv_mass_boost) if self.uv_block or self.uv_evaporate else 1.0
        if self.reincorporation is None:
            back = 0.0 * gas
        else:
            t_return = (18.0 * 1e10 / np.maximum(f.halo_mass, 1.0) if self.reincorporation == "halo_mass"
                        else halo_dynamical_time(f.z))
            back = self.ejected * -np.expm1(-f.dt * (kept if self.uv_block else 1.0) / t_return)
        self.ejected += removed - back
        if self.hot is not None:
            self.hot.hot += back
            back = 0.0
        f.gas_new = gas + back + self.R * formed
        f.stars_new = f.stars_new - self.R * formed
        metals = self.R * np.maximum(f.stars_metals_new - f.stars_metals, 0.0)
        f.stars_metals_new = f.stars_metals_new - metals
        f.gas_metals_new = f.gas_metals_new + metals
        if self.uv_evaporate:
            stay = np.exp(-f.dt * (1.0 - kept) / halo_dynamical_time(f.z))
            self.ejected += f.gas_new * (1.0 - stay)
            f.gas_new, f.gas_metals_new, f.dust_new = f.gas_new * stay, f.gas_metals_new * stay, f.dust_new * stay
