"""
Cooling threshold on halo mass.

While a halo is below the threshold, its gas is accreted and captured. However, 
it cannot cool, and so star formation and nuclear black hole accretion are switched 
off. The gas stays in its reservoirs and is used once the threshold is passed. 
"""
import numpy as np

from ..constants import Msun_g, m_p, k_B
from .halo_structure import virial_radius_velocity

def cooling_halo_mass_threshold(halo_mass, z, cosmology, *, T_vir_K=None, mass=None, reionised_below_z=None, T_vir_reionised_K=1.0e4, mu=1.22):
    """
    1.0 where gas can cool, 0.0 where it cannot. The halo can cool when T_vir = mu m_p V_vir^2 / (2 k_B) >= T_vir_K, or, if
    ``mass`` is given, when M_halo >= mass (which replaces the temperature condition). Below ``reionised_below_z`` the further
    condition T_vir >= T_vir_reionised_K applies. Unformed haloes never cool.
    """
    _, V_cms = virial_radius_velocity(np.where(halo_mass > 0, halo_mass, Msun_g), z, cosmology)
    T_vir = mu * m_p * V_cms ** 2 / (2.0 * k_B)
    if mass is not None:
        ok = halo_mass >= mass
    elif T_vir_K is not None:
        ok = T_vir >= T_vir_K
    else:
        ok = np.ones_like(halo_mass, dtype=bool)
    if reionised_below_z is not None and z < reionised_below_z:
        ok = ok & (T_vir >= T_vir_reionised_K)
    return np.where(ok & (halo_mass > 0), 1.0, 0.0)
