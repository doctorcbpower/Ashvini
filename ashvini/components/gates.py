"""
Cooling gate for the grid integrator, as a wrapper of its star formation law: a halo that cannot cool forms no stars, and records
none, so that no supernova wind is driven by it. The event integrator has its own (events.cooling_mass and related settings).

    integrator.star_formation = GatedStarFormation(integrator.star_formation, cfg)
"""
import numpy as np

from ..constants import Msun_g
from ..cosmology import PLANCK18
from ..processes.cooling import cooling_halo_mass_threshold


class GatedStarFormation:
    """The wrapped law's coefficient, zero below the thresholds of cfg.events (cooling_mass, cooling_T_vir_K, reionised_below_z)."""
    needs_frame = True

    def __init__(self, law, cfg):
        self.law, self.events = law, cfg.events

    def coefficient(self, f):
        if getattr(self.law, "needs_frame", False):
            k = self.law.coefficient(f)
        else:
            k = self.law.halo_rate_coefficient(f.z, f.halo_mass, f.gas)
        ev = self.events
        can = cooling_halo_mass_threshold(np.asarray(f.halo_mass, dtype=float) * Msun_g, f.z, PLANCK18,
                                          mass=None if ev.cooling_mass is None else ev.cooling_mass * Msun_g, T_vir_K=ev.cooling_T_vir_K,
                                          reionised_below_z=ev.reionised_below_z, T_vir_reionised_K=ev.cooling_T_vir_reionised_K)
        return np.where(can > 0.0, k, 0.0)

    def halo_rate_coefficient(self, z, halo_mass, gas_mass=None):
        return self.law.halo_rate_coefficient(z, halo_mass, gas_mass)
