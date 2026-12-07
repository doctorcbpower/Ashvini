"""Free-fall time of gas within a fixed radius, from the total mass enclosed there."""
import numpy as np

from ..black_holes_growth_slimdisk import time_freefall_enclosed


def free_fall_time(M_enc_msun, radius_pc):
    """
    t_ff = sqrt(R^3 / (2 G M_enc))  in Gyr, with M_enc the dark matter, gas, stars and black hole inside R.
    Returns +inf where M_enc <= 0 (an empty region has no gas to fall).
    """
    return time_freefall_enclosed(M_enc_msun, R_nuc_pc=radius_pc)


def inverse_free_fall_time(t_ff):
    """1 / t_ff in 1/Gyr, with 0 where t_ff is infinite or zero."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(np.isfinite(t_ff) & (t_ff > 0), 1.0 / t_ff, 0.0)
