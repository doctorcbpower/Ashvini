"""
UV-background suppression of gas accretion on to haloes (Okamoto, Gnedin & Frenk 2008), bound to a Config.

The physics, both the equilibrium form and Ashvini's rate-dependent correction to it, is in processes/reionization.py as functions
of explicit arguments. This module reads z_rei, gamma and omega from the Config passed as `cfg` (or config.DEFAULT), derives beta and
c_omega from them on each call, and supplies H(z) to the rate-dependent form.
"""
import numpy as np


from ..config import resolve
from ..constants import Gyr_s
from ..processes import reionization as _physics
from ..utils import hubble_rate_per_s

def _shape(cfg):
    """(z_rei, gamma, omega, beta, c_omega) for a configuration. beta and c_omega are derived, never stored."""
    r = resolve(cfg).reion
    return r.z_reion, r.gamma, r.omega, _physics.beta(r.z_reion, r.gamma), _physics.c_omega(r.omega)


def __getattr__(name):
    """Read-only access to the shape parameters of the default configuration (reion.omega, reion.beta, ...)."""
    names = ("z_rei", "gamma", "omega", "beta", "c_omega")
    if name in names:
        return _shape(None)[names.index(name)]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def s(x, y):
    """
    Suppression shape function (Okamoto, Gnedin & Frenk 2008): s(mu_c, omega) is the equilibrium
    fraction of the universal baryon accretion rate a halo retains.

    Delegates to processes.reionization.s -- see that module for the definition.
    """
    return _physics.s(x, y)


def M_c(z, cfg=None):
    """
    Characteristic mass scale for reionization (Okamoto et al. 2008): the mass at which the baryon
    fraction is suppressed by a factor of two compared to the universal value, because of the UV
    background. z_rei and gamma come from the configuration.
    """
    z_rei, gamma, *_ = _shape(cfg)
    return _physics.M_c(z, z_rei, gamma)


def mu_c(z, m_halo, cfg=None):
    """m_halo / M_c(z). Delegates to processes.reionization.mu_c."""
    z_rei, gamma, *_ = _shape(cfg)
    return _physics.mu_c(z, m_halo, z_rei, gamma)


def X(z, m_halo, cfg=None):
    """Delegates to processes.reionization.X."""
    z_rei, gamma, omega, *_ = _shape(cfg)
    return _physics.X(z, m_halo, z_rei, gamma, omega)


def epsilon(z, cfg=None):
    """Delegates to processes.reionization.epsilon."""
    z_rei, gamma, *_ = _shape(cfg)
    return _physics.epsilon(z, z_rei, gamma)


def uv_suppression_equilibrium(z_val, m_halo, cfg=None):
    """
    Fraction of the cosmological baryon accretion a halo of mass m_halo keeps at redshift z_val: the equilibrium suppression
    s(M / M_c(z), omega) of Okamoto, Gnedin & Frenk (2008), a function of mass and redshift only (1 above z = 10, 0 for a
    halo with no mass). No dependence on the growth rate, so it does not depend on the time step of the trees. The shape
    parameters come from the configuration; the function is processes.reionization.uv_suppression_equilibrium.
    """
    z_rei, gamma, omega, *_ = _shape(cfg)
    return _physics.uv_suppression_equilibrium(z_val, m_halo, z_rei, gamma, omega)


def _hubble_per_gyr(z):
    """H(z) in 1/Gyr from the package cosmology (utils, Planck18), the unit in which halo growth over halo mass is a rate."""
    return hubble_rate_per_s(z) * Gyr_s


def uv_suppression(z_val, m_halo, mdot_halo, cfg=None):
    """
    The rate-dependent suppression, processes.reionization.uv_suppression_equilibrium plus the correction for how fast the
    halo grows (processes.reionization.uv_suppression_rate_dependent), with the shape parameters from the configuration.
    H(z) is the package cosmology (Planck18, utils) in 1/Gyr, so that M H / Mdot_halo is dimensionless with halo growth in Msun/Gyr.
    (Before this was fixed H was passed in km/s/Mpc, a factor of 978 too large, which set the inflow to zero for most of the
    history of most haloes; see docs/UV_SUPPRESSION_AUDIT.md.)
    """
    z_rei, gamma, omega, *_ = _shape(cfg)
    return _physics.uv_suppression_rate_dependent(z_val, m_halo, mdot_halo, _hubble_per_gyr, z_rei, gamma, omega)

from ..config import retire_module_values as _retire  # noqa: E402

_retire(__name__, {
    "z_rei": "config.reion.z_reion", "gamma": "config.reion.gamma", "omega": "config.reion.omega",
    "beta": "config.reion.z_reion or gamma (beta is derived)", "c_omega": "config.reion.omega (c_omega is derived)",
})
