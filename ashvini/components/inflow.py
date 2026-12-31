import numpy as np

from . import reionization as reion
from .. import utils
from ..config import resolve
from ..fiducial_parameters import FIDUCIAL
from ..processes.accretion import smoothed_rate, cold_hot_mode_suppression
from ..utils import Omega_b, Omega_m


def smoothed_growth_rate(redshift, halo_mass_rate, cfg=None):
    """
    Halo growth rate after cfg.accretion.smoothing_t_dyn halo dynamical times, R_200 / V_200 = 1 / (sqrt(delta_vir / 2) H(z)).
    ``halo_mass_rate`` is (..., n) on the redshift grid ``redshift`` (n,). With the setting at 0 it is returned as given.
    """
    fraction = resolve(cfg).accretion.smoothing_t_dyn
    if fraction == 0:
        return halo_mass_rate
    return smoothed_rate(halo_mass_rate, utils.time_at_z(redshift), smoothing_time(redshift, cfg))


def smoothing_time(redshift, cfg=None):
    """Time (Gyr) on which the store of smoothed_growth_rate empties: cfg.accretion.smoothing_t_dyn halo dynamical times."""
    hubble = utils.cosmo.H(redshift).to("1/Gyr").value
    return resolve(cfg).accretion.smoothing_t_dyn / (np.sqrt(0.5 * FIDUCIAL.delta_vir) * hubble)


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
    Gas accretion rate on to the galaxy: the halo mass growth rate, smoothed (smoothed_growth_rate), times the baryon fraction, reduced by
    the photoionisation (UV) suppression after reionisation (Okamoto et al 2008; cfg.reionization).
    See gas_inflow_rate above for the equation. The UV suppression lives inside this function, so
    replacing the inflow replaces it too.
    """

    def __init__(self, config=None):
        self.config = config  # None = config.DEFAULT

    def rate(self, redshift, halo_mass, halo_mass_rate):
        """Msun/Gyr, same shape as halo_mass. The last axis is the time grid; every halo shares the redshifts."""
        grid = np.asarray(redshift, dtype=float)
        halo_mass_rate = smoothed_growth_rate(grid if grid.ndim == 1 else grid[0], halo_mass_rate, self.config)
        return self.suppressed_rate(redshift, halo_mass, halo_mass_rate)

    def suppressed_rate(self, redshift, halo_mass, halo_mass_rate):
        """
        Gas accretion rate for a growth rate that has already been smoothed: the baryon fraction, the UV suppression (either form),
        the preventive factor and the high-mass cut-off. Both integrators take their inflow from here.
        """
        rate = gas_inflow_rate(redshift, halo_mass, halo_mass_rate, cfg=self.config)
        acc = resolve(self.config).accretion
        if acc.preventive_factor != 1.0:
            rate = rate * acc.preventive_factor
        if acc.hot_mass_Msun is not None:
            rate = rate * cold_hot_mode_suppression(halo_mass, M_hot=acc.hot_mass_Msun, phi=acc.hot_sharpness)
        return rate
