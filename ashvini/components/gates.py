"""
Cooling threshold (events.cooling_mass, cooling_T_vir_K, reionised_below_z): a halo that cannot cool forms no stars, and records
none, so that no supernova wind is driven by it. The grid integrator applies it from its own configuration (``can_cool``);
GatedStarFormation wraps a star formation law for use outside it.
"""
import numpy as np

from ..constants import Msun_g
from ..cosmology import PLANCK18
from ..processes.cooling import cooling_halo_mass_threshold


def threshold_set(events):
    """Whether any cooling threshold is configured."""
    return events.cooling_mass is not None or events.cooling_T_vir_K is not None or events.reionised_below_z is not None


def can_cool(halo_mass, z, events):
    """True where haloes of these masses (Msun) can cool at z, by the thresholds of ``events``."""
    return cooling_halo_mass_threshold(np.asarray(halo_mass, dtype=float) * Msun_g, z, PLANCK18,
                                       mass=None if events.cooling_mass is None else events.cooling_mass * Msun_g,
                                       T_vir_K=events.cooling_T_vir_K, reionised_below_z=events.reionised_below_z,
                                       T_vir_reionised_K=events.cooling_T_vir_reionised_K) > 0.0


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
        return np.where(can_cool(f.halo_mass, f.z, self.events), k, 0.0)

    def halo_rate_coefficient(self, z, halo_mass, gas_mass=None):
        return self.law.halo_rate_coefficient(z, halo_mass, gas_mass)
