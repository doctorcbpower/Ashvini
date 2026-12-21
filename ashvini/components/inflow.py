import numpy as np

from . import reionization as reion
from ..config import resolve
from ..utils import Omega_b, Omega_m


def gas_inflow_rate(redshift, halo_mass, halo_mass_dot, UV_background=None, cfg=None):
    """
    Cosmological baryonic accretion rate, modulated by UV suppression.

    Args:
        redshift (float): Redshift.
        halo_mass (float): Halo mass.
        halo_mass_dot (float): Halo mass accretion rate.
        UV_background (bool): UVB on or off; None takes cfg.reion.UVB_enabled.
        cfg: Config (default config.DEFAULT).

    Returns:
        Float: The baryonic cosmological accretion rate.
    """
    if UV_background is None:
        UV_background = resolve(cfg).reion.UVB_enabled
    gas_accretion_rate = (Omega_b / Omega_m) * halo_mass_dot
    if UV_background and resolve(cfg).reion.form == "equilibrium":
        gas_accretion_rate *= reion.uv_suppression_equilibrium(redshift, halo_mass, cfg)
    elif UV_background:
        if cfg is None:
            gas_accretion_rate *= reion.uv_suppression(redshift, halo_mass, halo_mass_dot)
        else:
            gas_accretion_rate *= reion.uv_suppression(redshift, halo_mass, halo_mass_dot, cfg)

    return np.asarray(gas_accretion_rate)


class CosmicInflow:
    """
    Gas accretion rate on to the galaxy: the halo mass growth rate times the baryon fraction, reduced by
    the photoionisation (UV) suppression after reionisation (Okamoto et al 2008; cfg.reionization).
    See gas_inflow_rate above for the equation. The UV suppression lives inside this function, so
    replacing the inflow replaces it too.
    """

    def __init__(self, config=None):
        self.config = config  # None = config.DEFAULT

    def rate(self, redshift, halo_mass, halo_mass_rate):
        """Msun/Gyr, same shape as halo_mass."""
        return gas_inflow_rate(redshift, halo_mass, halo_mass_rate, cfg=self.config)
