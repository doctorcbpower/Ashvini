"""Halo structure: the dark matter inside a radius, and the radius that bounds the galaxy."""
import numpy as np

from ..paper_reservoir import virial_radius_velocity          # R_vir and V_vir for a mean density of 200 rho_crit(z)
from ..paper_reservoir_params import PAPER_PARAMS
from ..paper_reservoir import F_B_FIDUCIAL

__all__ = ["virial_radius_velocity", "nfw_dark_matter_mass", "galaxy_radius"]


def nfw_dark_matter_mass(halo_mass, x, c_nfw=PAPER_PARAMS.c_nfw, f_b=F_B_FIDUCIAL):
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
