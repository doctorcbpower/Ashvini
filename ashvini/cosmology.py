"""
Cosmology: the one place that says how fast the Universe expands and how old it is at a given redshift.

Anything that needs H(z), the critical density, or a cosmic time should take a cosmology object from here and call its
methods, so that a run uses one cosmology throughout. Two are provided, and there is deliberately no default:

    MENON_POWER_2024   flat matter + Lambda, H0 = 67.8 km/s/Mpc, Omega_m = 0.308 (the cosmology of the merger trees)
    PLANCK18           the astropy Planck18 tables used by the one-zone model

Both offer the same methods: ``H_per_s(z)``, ``rho_crit_cgs(z)``, ``time_at_z(z)`` (Gyr) and ``z_at_time(t)`` (Gyr).
"""
import numpy as np

from .constants import G, Gyr_s, pc_cm
from . import utils


class FlatLCDM:
    """
    Flat matter + Lambda cosmology (no radiation) with closed-form cosmic time,

        H(z) = H0 sqrt(Om (1 + z)^3 + OL),
        t(z) = 2 / (3 H0 sqrt(OL)) arcsinh( sqrt(OL / Om) (1 + z)^(-3/2) ),

    which inverts to 1 + z = [ sqrt(Om / OL) sinh(3 H0 sqrt(OL) t / 2) ]^(-2/3).
    """

    def __init__(self, omega_m, omega_lambda, H0_km_s_mpc):
        if abs(omega_m + omega_lambda - 1.0) > 1e-9:
            raise ValueError("FlatLCDM is flat: omega_m + omega_lambda must equal 1")
        self.omega_m, self.omega_lambda, self.H0_km_s_mpc = float(omega_m), float(omega_lambda), float(H0_km_s_mpc)
        self.H0_per_s = self.H0_km_s_mpc * 1.0e5 / (1.0e6 * pc_cm)       # km/s/Mpc -> 1/s
        self.H0_per_Gyr = self.H0_per_s * Gyr_s

    def H_per_s(self, z):
        return self.H0_per_s * np.sqrt(self.omega_m * (1.0 + np.asarray(z, dtype=float)) ** 3 + self.omega_lambda)

    def rho_crit_cgs(self, z):
        """Critical density, g/cm^3."""
        return 3.0 * self.H_per_s(z) ** 2 / (8.0 * np.pi * G)

    def time_at_z(self, z):
        """cosmic time in Gyr"""
        x = np.sqrt(self.omega_lambda / self.omega_m) * (1.0 + np.asarray(z, dtype=float)) ** -1.5
        return 2.0 / (3.0 * self.H0_per_Gyr * np.sqrt(self.omega_lambda)) * np.arcsinh(x)

    def z_at_time(self, t_gyr):
        arg = 1.5 * self.H0_per_Gyr * np.sqrt(self.omega_lambda) * np.asarray(t_gyr, dtype=float)
        return (np.sqrt(self.omega_m / self.omega_lambda) * np.sinh(arg)) ** (-2.0 / 3.0) - 1.0

    def __repr__(self):
        return f"FlatLCDM(omega_m={self.omega_m}, omega_lambda={self.omega_lambda}, H0={self.H0_km_s_mpc})"


class Planck18Tables:
    """The astropy Planck18 cosmology, evaluated through the interpolation tables in ``ashvini.utils``."""

    def H_per_s(self, z):
        return utils.h_of_z(z) * 100.0 * 1.0e5 / (1.0e6 * pc_cm)

    def rho_crit_cgs(self, z):
        return 3.0 * self.H_per_s(z) ** 2 / (8.0 * np.pi * G)

    def time_at_z(self, z):
        return utils.time_at_z(z)

    def z_at_time(self, t_gyr):
        return utils.z_at_time(t_gyr)

    def __repr__(self):
        return "Planck18Tables()"


MENON_POWER_2024 = FlatLCDM(omega_m=0.308, omega_lambda=0.692, H0_km_s_mpc=67.8)
PLANCK18 = Planck18Tables()


def interpolate_tree_onto_grid(tree_mass_msun, tree_redshift, target_redshift, cosmology=PLANCK18):
    """
    Halo masses of a tree interpolated onto a redshift grid, linear in cosmic time of ``cosmology``.

    ``tree_mass_msun`` has shape (N, n_tree), chronological, against ``tree_redshift`` of shape (n_tree,). Masses below the
    tree's resolution limit are already 0 and interpolate smoothly into the first resolved value. Returns an
    (N, len(target_redshift)) array. The target redshifts should lie within the tree's range, or np.interp clips them.
    """
    tree_mass_msun = np.atleast_2d(tree_mass_msun)
    t_tree = cosmology.time_at_z(np.asarray(tree_redshift, dtype=float))
    t_target = cosmology.time_at_z(np.asarray(target_redshift, dtype=float))
    return np.array([np.interp(t_target, t_tree, row) for row in tree_mass_msun])


def uniform_time_grid(z_start, z_end, n_steps, cosmology):
    """
    Redshifts of ``n_steps`` nodes uniform in the cosmic time of ``cosmology``, from ``z_start`` to ``z_end``.

    The end points are set exactly to remove the round-off of the time-to-redshift inversion.
    """
    t = np.linspace(cosmology.time_at_z(np.array([z_start]))[0], cosmology.time_at_z(np.array([z_end]))[0], n_steps)
    z = np.asarray(cosmology.z_at_time(t), dtype=float)
    z[0], z[-1] = z_start, z_end
    return z
