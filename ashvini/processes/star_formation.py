"""Star formation in a gas reservoir."""
import numpy as np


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
