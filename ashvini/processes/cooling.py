"""
Optional cooling threshold on halo mass.

While a halo is below the threshold (a halo mass, or the equivalent virial temperature) its gas still arrives and is
captured as usual, but it cannot cool, so star formation and nuclear black hole accretion are switched off. The gas stays in
its reservoirs and is used once the threshold is passed. Off unless a threshold is given.
"""
import numpy as np

from ..paper_reservoir import virial_radius_velocity

m_p_cgs, k_B_cgs = 1.6726219e-24, 1.380649e-16


def cooling_halo_mass_threshold(halo_mass, z, om, ol, H0, *, T_vir_K=None, mass=None, reionised_below_z=None,
                 T_vir_reionised_K=1.0e4, mu=1.22):
    """
    1.0 where gas can cool, 0.0 where it cannot. The halo can cool when T_vir = mu m_p V_vir^2 / (2 k_B) >= T_vir_K, or, if
    ``mass`` is given, when M_halo >= mass (which replaces the temperature condition). Below ``reionised_below_z`` the further
    condition T_vir >= T_vir_reionised_K applies. Unformed haloes never cool.
    """
    _, V_cms = virial_radius_velocity(np.where(halo_mass > 0, halo_mass, 1.0), z, om, ol, H0)
    T_vir = mu * m_p_cgs * V_cms ** 2 / (2.0 * k_B_cgs)
    if mass is not None:
        ok = halo_mass >= mass
    elif T_vir_K is not None:
        ok = T_vir >= T_vir_K
    else:
        ok = np.ones_like(halo_mass, dtype=bool)
    if reionised_below_z is not None and z < reionised_below_z:
        ok = ok & (T_vir >= T_vir_reionised_K)
    return np.where(ok & (halo_mass > 0), 1.0, 0.0)
