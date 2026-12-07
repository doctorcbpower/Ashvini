"""
Halo scales from the virial mass and redshift, for the supernova wind models that depend on the escape speed.

These are thin wrappers over ``ashvini.processes.halo_structure.virial_radius_velocity``, so the one-zone model and the
reservoir model share one implementation. The virial radius is that of a sphere of mean density Delta (= 200) times the
critical density at z; the escape speed is sqrt(2) times the circular speed at that radius (v_esc^2 = 2 V_c^2, a convention,
not a derivation). CGS; halo mass in Msun. The cosmology is an argument; the one-zone model uses the Planck18 tables.
"""
import numpy as np

from .constants import Msun_g, m_p, k_B
from .cosmology import PLANCK18
from .processes.halo_structure import virial_radius_velocity

MU_NEUTRAL = 1.22        # mean molecular weight of neutral primordial gas


def hubble_s(z, cosmology=PLANCK18):
    """H(z) in 1/s."""
    return cosmology.H_per_s(z)


def rho_crit(z, cosmology=PLANCK18):
    """Critical density, g/cm^3."""
    return cosmology.rho_crit_cgs(z)


def r_vir_cm(halo_mass, z, Delta=200.0, cosmology=PLANCK18):
    return virial_radius_velocity(np.asarray(halo_mass, dtype=float) * Msun_g, z, cosmology, Delta)[0]


def v_circ_cms(halo_mass, z, Delta=200.0, cosmology=PLANCK18):
    return virial_radius_velocity(np.asarray(halo_mass, dtype=float) * Msun_g, z, cosmology, Delta)[1]


def v_esc_cms(halo_mass, z, Delta=200.0, cosmology=PLANCK18):
    return np.sqrt(2.0) * v_circ_cms(halo_mass, z, Delta, cosmology)


def T_vir_K(halo_mass, z, Delta=200.0, mu=MU_NEUTRAL, cosmology=PLANCK18):
    """Virial temperature, mu m_p V_c^2 / (2 k_B), K."""
    return mu * m_p * v_circ_cms(halo_mass, z, Delta, cosmology) ** 2 / (2.0 * k_B)
