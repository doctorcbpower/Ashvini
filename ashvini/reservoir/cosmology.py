"""
One flat LCDM cosmology for the whole calculation: cosmic time, H(z), the time grid and the tree interpolation.

The earlier model mixed two: Planck18 tables for cosmic time and H(z) in the AGN wind, and H0 = 67.8, Omega_m = 0.308 for
the halo structure. ``PaperCosmology`` uses the second for everything. The two differ by 4.4 Myr in the duration of the
z = 25 to 5 run, about 0.09 e-folds of Salpeter growth.
"""
import numpy as np

from ..constants import Gyr_s, pc_cm
from ..paper_reservoir import OMEGA_LAMBDA_FIDUCIAL, OMEGA_M_FIDUCIAL
from ..utils import time_at_z as _time_at_z_planck18


class PaperCosmology:
    """
    Flat matter + Lambda cosmology (no radiation) with closed-form cosmic time.

    t(z) = 2 / (3 H0 sqrt(OL)) * arcsinh( sqrt(OL / Om) (1 + z)^(-3/2) ), which inverts to
    1 + z = [ sqrt(Om / OL) sinh(3 H0 sqrt(OL) t / 2) ]^(-2/3).
    Defaults are the cosmology of the merger trees and the virial quantities (Menon & Power 2024).
    """

    def __init__(self, omega_m=OMEGA_M_FIDUCIAL, omega_lambda=OMEGA_LAMBDA_FIDUCIAL, H0_km_s_mpc=67.8):
        if abs(omega_m + omega_lambda - 1.0) > 1e-9:
            raise ValueError("PaperCosmology is flat: omega_m + omega_lambda must equal 1")
        self.omega_m, self.omega_lambda, self.H0_km_s_mpc = float(omega_m), float(omega_lambda), float(H0_km_s_mpc)
        self.H0_per_s = self.H0_km_s_mpc * 1.0e5 / (1.0e6 * pc_cm)       # km/s/Mpc -> 1/s
        self.H0_per_Gyr = self.H0_per_s * Gyr_s

    def H_per_s(self, z):
        return self.H0_per_s * np.sqrt(self.omega_m * (1.0 + np.asarray(z, dtype=float)) ** 3 + self.omega_lambda)

    def time_at_z(self, z):
        """cosmic time in Gyr"""
        x = np.sqrt(self.omega_lambda / self.omega_m) * (1.0 + np.asarray(z, dtype=float)) ** -1.5
        return 2.0 / (3.0 * self.H0_per_Gyr * np.sqrt(self.omega_lambda)) * np.arcsinh(x)

    def z_at_time(self, t_gyr):
        arg = 1.5 * self.H0_per_Gyr * np.sqrt(self.omega_lambda) * np.asarray(t_gyr, dtype=float)
        return (np.sqrt(self.omega_m / self.omega_lambda) * np.sinh(arg)) ** (-2.0 / 3.0) - 1.0

    def __repr__(self):
        return f"PaperCosmology(omega_m={self.omega_m}, omega_lambda={self.omega_lambda}, H0={self.H0_km_s_mpc})"


def uniform_time_grid(z_start=25.0, z_end=5.0, n_steps=801, cosmology=None):
    """Redshifts of n_steps nodes uniform in cosmic time from z_start to z_end, in the given cosmology (None: Planck18 tables,
    as in the frozen production script)."""
    from ..utils import z_at_time as _z_at_time_planck18
    if cosmology is None:
        t = np.linspace(_time_at_z_planck18(np.array([z_start]))[0], _time_at_z_planck18(np.array([z_end]))[0], n_steps)
        return _z_at_time_planck18(t)
    t = np.linspace(cosmology.time_at_z(z_start), cosmology.time_at_z(z_end), n_steps)
    z = cosmology.z_at_time(t)
    z[0], z[-1] = z_start, z_end          # remove round-off at the end points
    return z


def interpolate_tree_onto_grid(tree_mass_msun, tree_redshift, target_redshift, cosmology=None):
    """Halo masses of a tree interpolated onto a redshift grid, linear in cosmic time in the chosen cosmology."""
    tree_mass_msun = np.atleast_2d(tree_mass_msun)
    tfun = _time_at_z_planck18 if cosmology is None else cosmology.time_at_z
    t_tree, t_target = tfun(np.asarray(tree_redshift, dtype=float)), tfun(np.asarray(target_redshift, dtype=float))
    return np.array([np.interp(t_target, t_tree, row) for row in tree_mass_msun])
