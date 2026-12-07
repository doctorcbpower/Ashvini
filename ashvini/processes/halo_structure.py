"""Halo structure: the dark matter inside a radius, and the radius that bounds the galaxy."""
import numpy as np

from ..constants import G, Msun_g
from ..paper_reservoir_params import PAPER_PARAMS

__all__ = ["virial_radius_velocity", "nfw_dark_matter_mass", "galaxy_radius"]


def virial_radius_velocity(halo_mass, z, cosmology, delta_vir=PAPER_PARAMS.delta_vir):
    """
    R_vir (cm) and V_vir (cm/s) of a halo of mass ``halo_mass`` (Msun) at redshift z, from

        M = (4 pi / 3) delta_vir rho_crit(z) R_vir^3,     V_vir = sqrt(G M / R_vir),

    with delta_vir = 200 times the critical density of ``cosmology`` (see ashvini.cosmology).
    """
    M_g = np.asarray(halo_mass, dtype=float) * Msun_g
    R_vir_cm = (3.0 * M_g / (4.0 * np.pi * delta_vir * cosmology.rho_crit_cgs(z))) ** (1.0 / 3.0)
    return R_vir_cm, np.sqrt(G * M_g / R_vir_cm)


def nfw_dark_matter_mass(halo_mass, x, c_nfw=PAPER_PARAMS.c_nfw, f_b=PAPER_PARAMS.f_b):
    """
    Dark matter mass inside r = x R_vir for an NFW halo of concentration c_nfw,

        M_DM(<r) = (1 - f_b) M_halo m(c x) / m(c),     m(y) = ln(1 + y) - y / (1 + y).
    """
    m = lambda y: np.log1p(y) - y / (1.0 + y)
    return (1.0 - f_b) * np.asarray(halo_mass, dtype=float) * m(c_nfw * x) / m(c_nfw)


def galaxy_radius(R_vir_cm, n_rd, lam_median):
    """
    Radius that bounds the galaxy: n_rd scale lengths of an exponential disc of scale length lambda R_vir / sqrt(2)
    (Mo, Mao & White 1998 with j_d / m_d = 1),

        R_gal = n_rd lambda R_vir / sqrt(2).
    """
    return n_rd * lam_median * R_vir_cm / np.sqrt(2.0)
