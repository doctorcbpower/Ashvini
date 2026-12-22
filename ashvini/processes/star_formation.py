"""Star formation in a gas reservoir."""
import numpy as np

from ..constants import FREEFALL_IN_HUBBLE_TIMES
from ..utils import Hubble_time


def time_freefall(redshift):
    """Free-fall time FREEFALL_IN_HUBBLE_TIMES (0.141) t_Hubble(z) in Gyr, shared by star formation and black hole growth."""
    return FREEFALL_IN_HUBBLE_TIMES * Hubble_time(redshift)


def star_formation_demand(gas, t_ff, epsilon, dt):
    """
    Mass a reservoir would turn into stars in a time dt (any consistent units, e.g. g, s),

        epsilon_sf M_gas dt / t_ff,

    a fixed efficiency per free-fall time of the gas within the reservoir's radius. Zero where t_ff is infinite. This is a
    demand: whether the reservoir can meet it alongside the black hole's is decided in ``budget``.
    """
    t_ff = np.asarray(t_ff, dtype=float)
    ok = np.isfinite(t_ff) & (t_ff > 0)
    return np.where(ok, epsilon * np.asarray(gas, dtype=float) / np.where(ok, t_ff, 1.0) * dt, 0.0)
