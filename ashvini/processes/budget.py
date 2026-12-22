"""Gas is conserved: a reservoir cannot give more than it holds."""
import numpy as np

from ..constants import Msun_g


def sharing_factor(total_demand, stock):
    """
    Fraction of each demand that a reservoir can meet: 1 when the stock covers the total demand, else stock / total demand,
    so that competing demands (star formation and black hole accretion in the nucleus) are all reduced by the same factor.
    """
    return np.where(total_demand > stock, stock / np.where(total_demand > 0, total_demand, 1.0), 1.0)


def settle(x, ref, name):
    """Zero round-off-level negatives (relative to the reference stock, with a floor of one solar mass); anything larger is a bug and raises."""
    if np.any(x < -1e-9 * np.maximum(np.abs(ref), Msun_g)):
        raise FloatingPointError(f"negative {name}: min {np.min(x):.3e}")
    return np.maximum(x, 0.0)
