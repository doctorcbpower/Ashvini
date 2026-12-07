"""
Cosmology for the reservoir model. The cosmology classes now live in ``ashvini.cosmology``; this module keeps the names the
reservoir model and its scripts have always used, and the time grid.

The earlier model mixed two cosmologies: Planck18 tables for cosmic time and H(z) in the AGN wind, and H0 = 67.8,
Omega_m = 0.308 for the halo structure. ``PaperCosmology`` uses the second for everything. The two differ by 4.4 Myr in the
duration of the z = 25 to 5 run, about 0.09 e-folds of Salpeter growth.
"""
import numpy as np

from ..cosmology import FlatLCDM, MENON_POWER_2024, PLANCK18, interpolate_tree_onto_grid as _interpolate


class PaperCosmology(FlatLCDM):
    """``FlatLCDM`` with the cosmology of the merger trees (Menon & Power 2024) as defaults. Kept for existing callers."""

    def __init__(self, omega_m=MENON_POWER_2024.omega_m, omega_lambda=MENON_POWER_2024.omega_lambda,
                 H0_km_s_mpc=MENON_POWER_2024.H0_km_s_mpc):
        super().__init__(omega_m, omega_lambda, H0_km_s_mpc)

    def __repr__(self):
        return f"PaperCosmology(omega_m={self.omega_m}, omega_lambda={self.omega_lambda}, H0={self.H0_km_s_mpc})"


def uniform_time_grid(z_start=25.0, z_end=5.0, n_steps=801, cosmology=None):
    """Redshifts of n_steps nodes uniform in cosmic time from z_start to z_end, in the given cosmology (None: Planck18 tables,
    as in the frozen production script)."""
    if cosmology is None:
        t = np.linspace(PLANCK18.time_at_z(np.array([z_start]))[0], PLANCK18.time_at_z(np.array([z_end]))[0], n_steps)
        return PLANCK18.z_at_time(t)
    t = np.linspace(cosmology.time_at_z(z_start), cosmology.time_at_z(z_end), n_steps)
    z = cosmology.z_at_time(t)
    z[0], z[-1] = z_start, z_end          # remove round-off at the end points
    return z


def interpolate_tree_onto_grid(tree_mass_msun, tree_redshift, target_redshift, cosmology=None):
    """Halo masses of a tree interpolated onto a redshift grid, linear in cosmic time in the chosen cosmology (None: Planck18)."""
    return _interpolate(tree_mass_msun, tree_redshift, target_redshift, PLANCK18 if cosmology is None else cosmology)
