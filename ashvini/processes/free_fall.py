"""Free-fall time of gas within a fixed radius, from the total mass enclosed there."""
import numpy as np

from ..constants import G


def free_fall_time(M_enc_g, radius_cm):
    """
    t_ff = sqrt(R^3 / (2 G M_enc))  in s, with M_enc the dark matter, gas, stars and black hole inside R.
    Returns +inf where M_enc <= 0 (an empty region has no gas to fall).
    """
    M_enc_g = np.asarray(M_enc_g, dtype=float)
    resolved = M_enc_g > 0
    t_ff = np.sqrt(radius_cm ** 3 / (2.0 * G * np.where(resolved, M_enc_g, 1.0)))
    return np.where(resolved, t_ff, np.inf)


def inverse_free_fall_time(t_ff):
    """1 / t_ff in 1/s, with 0 where t_ff is infinite or zero."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(np.isfinite(t_ff) & (t_ff > 0), 1.0 / t_ff, 0.0)
