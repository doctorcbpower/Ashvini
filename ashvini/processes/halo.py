"""
Halo scales from the virial mass and redshift, for the supernova wind models that depend on the escape speed.

These are thin wrappers over ``ashvini.processes.halo_structure.virial_radius_velocity``, so the one-zone model and the
reservoir model share one implementation. The virial radius is that of a sphere of mean density Delta (= 200) times the
critical density at z; the escape speed is sqrt(2) times the circular speed at that radius (v_esc^2 = 2 V_c^2, a convention,
not a derivation). CGS; halo mass in Msun. The cosmology is an argument; the one-zone model uses the Planck18 tables.
"""
import numpy as np

from ..constants import G, Msun_g, m_p, k_B, MU_NEUTRAL
from ..cosmology import PLANCK18
from .halo_structure import virial_radius_velocity



def hubble_s(z, cosmology=PLANCK18):
    """H(z) in 1/s."""
    return cosmology.H_per_s(z)


def isothermal_velocity_dispersion(halo_mass_g, H_per_s):
    """
    Velocity dispersion (cm/s) of an isothermal halo, sigma = [(5 sqrt(2) / 2) G H(z) M_halo]^(1/3), from the virial relations
    R_v = sigma / (5 sqrt(2) H) and M_v = 2 sigma^2 R_v / G (Power, Zubovas, Nayakshin & King 2011, eq. 18). Halo mass in g, H in 1/s;
    zero where the halo has no mass.
    """
    halo_mass_g = np.asarray(halo_mass_g, dtype=float)
    resolved = halo_mass_g > 0
    sigma = (2.5 * np.sqrt(2) * G * H_per_s * np.where(resolved, halo_mass_g, 1.0)) ** (1.0 / 3.0)
    return np.where(resolved, sigma, 0.0)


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
