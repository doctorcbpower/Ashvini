"""
Escape of supernova energy from a turbulent gas disc through low-column channels.

A supernova remnant in gas of hydrogen density n sweeps a column N_crit = n R_cool before it radiates. The columns out of the disc from
its midplane are spread lognormally about their mean, with a width set by the turbulent Mach number. The escape fraction f_esc is the
fraction of directions (by area) with a column below N_crit. A fraction f_esc of the supernovae then drive an energy-driven wind and the
rest a momentum-driven one.

This is a closure to be tested against isolated discs, not a derivation: a blast wave is not a ray of light, the mean density stands in
for the density at the explosion site, and channels opened by earlier supernovae are ignored. Pure functions of arrays; CGS except
where a name says otherwise.

The literature values used below were written from memory and have NOT been checked against the papers: the cooling radius (Kim &
Ostriker 2015; its metallicity dependence from Cioffi, McKee & Bertschinger 1988) and the column variance (Thompson & Krumholz 2016).
"""
import numpy as np
from scipy.special import ndtr

from ..constants import m_H, pc_cm

X_HYDROGEN = 0.752


def cooling_radius_cm(n_H, Z_rel=1.0):
    """
    Radius at which a single 1e51 erg remnant forms its shell, 22.6 n^-0.42 pc at solar metallicity (Kim & Ostriker 2015), times
    Z_rel^(-1/7). Z_rel is in solar units and is held at 0.01 below that.
    """
    return 22.6 * pc_cm * np.asarray(n_H, dtype=float) ** -0.42 * np.maximum(Z_rel, 0.01) ** (-1.0 / 7.0)


def critical_column(n_H, Z_rel=1.0):
    """N_crit = n_H R_cool, H nuclei per cm^2."""
    return np.asarray(n_H, dtype=float) * cooling_radius_cm(n_H, Z_rel)


def mach_number(sigma_turb_1d, sound_speed):
    """Three-dimensional turbulent Mach number, sqrt(3) sigma_1D / c_s."""
    return np.sqrt(3.0) * np.asarray(sigma_turb_1d, dtype=float) / sound_speed


def column_width(mach, b=0.5):
    """
    Width of the lognormal column distribution, s^2 = ln(1 + R b^2 M^2). R is the ratio of the column to the density variance for a
    turbulent spectrum of slope 2.5, 1 / (2 M) (Thompson & Krumholz 2016), held at 0.5 below M = 1. b is the forcing parameter
    (1/3 solenoidal, 1 compressive).
    """
    mach = np.asarray(mach, dtype=float)
    R = 0.5 / np.maximum(mach, 1.0)
    return np.sqrt(np.log1p(R * (b * mach) ** 2))


def escape_fraction(critical, mean_column, width):
    """Fraction of directions with a column below ``critical`` for a lognormal of this mean (by area) and width s."""
    critical, mean_column = np.asarray(critical, dtype=float), np.asarray(mean_column, dtype=float)
    ok = (critical > 0) & (mean_column > 0) & (np.asarray(width) > 0)
    s = np.where(ok, width, 1.0)
    x = np.log(np.where(ok, critical, 1.0) / np.where(ok, mean_column, 1.0))
    return np.where(ok, ndtr((x + 0.5 * s ** 2) / s), 0.0)


def disc_gas_state(gas_mass_g, half_mass_radius_cm, circular_speed, sigma_turb_1d):
    """
    Mean state of a disc holding ``gas_mass_g``, half of it inside ``half_mass_radius_cm``: the half-height
    H = R min(1, sigma_turb / v_c), the column from the midplane out of one face N = X Sigma / (2 m_H) with
    Sigma = M / (2 pi R^2), and the mean density n_H = N / H. Returns (H, N, n_H); N and n_H are 0 with no gas or no size.
    """
    R = np.asarray(half_mass_radius_cm, dtype=float)
    ok = R > 0
    R_safe = np.where(ok, R, 1.0)
    H = R_safe * np.minimum(1.0, sigma_turb_1d / np.where(ok, circular_speed, 1.0))
    N = X_HYDROGEN * np.maximum(gas_mass_g, 0.0) / (2.0 * np.pi * R_safe ** 2) / (2.0 * m_H)
    return np.where(ok, H, 0.0), np.where(ok, N, 0.0), np.where(ok, N / H, 0.0)


def mixed_loading(f_esc, momentum_loading, energy_loading):
    """(1 - f_esc) eta_momentum + f_esc eta_energy."""
    return (1.0 - f_esc) * momentum_loading + f_esc * energy_loading
