"""
The analytic model of Bower et al. (2017, MNRAS 465, 32): supernova-driven outflows stop being buoyant in hot haloes, gas builds
up, and the black hole grows until its feedback energy matches the binding energy. Pure functions; the components that use them
are in components/buoyancy.py. Masses in Msun, times in Gyr.
"""
import numpy as np

from ..constants import G, Msun_g, c
from .halo_structure import virial_radius_velocity

M_SEED, M_HALO_SEED = 1.4e5, 1.0e10      # Msun (Section 2.4)
N0 = 3.0                                 # cm^-3, eq. 9
T_INF_GYR = 11.3                         # growth time of a seed at density N0 (Section 2.2.3): it sets the accretion rate
KAPPA = 1.0 / (T_INF_GYR * M_SEED * np.sqrt(N0))   # dM_BH/dt = KAPPA sqrt(n_bh) M_BH^2: eq. 1 with sound speed^3 ~ sqrt(n)
EPSILON = 0.015                          # feedback energy per rest mass accreted: the EAGLE value (not stated for the analytic model)
X0 = 0.94                                # normalisation of the binding-energy radius; NOT given in the paper, fitted to its Figure 2


def delta(z, omega_m, omega_lambda):
    """Delta_z = (Omega_m (1+z)^3 + Omega_Lambda)^(1/3)."""
    return (omega_m * (1.0 + z) ** 3 + omega_lambda) ** (1.0 / 3.0)


def critical_mass(delta_z):
    """Eq. 5: the halo mass above which the outflow is not buoyant."""
    return 1.0e12 * delta_z ** -0.375


def mass_loading(halo_mass, delta_z):
    """Eq. 6, beta = (M / M_crit)^(-8/9) below M_crit; zero above, where the outflow is trapped and removes nothing."""
    x = np.asarray(halo_mass, dtype=float) / critical_mass(delta_z)
    return np.where((x > 0) & (x < 1), np.where(x > 0, x, 1.0) ** (-8.0 / 9.0), 0.0)


def central_density(halo_mass, delta_z):
    """Eq. 9 (second, rounded form): gas density around the black hole, cm^-3."""
    return N0 * (np.asarray(halo_mass, dtype=float) / 1.0e12) ** (4.0 / 3.0) * delta_z ** 2.5


def bondi_growth(bh_mass, density, dt):
    """Black hole mass after dt at fixed density (exact); inf where it would pass the finite-time singularity (eq. 2)."""
    bh_mass = np.asarray(bh_mass, dtype=float)
    inverse = 1.0 / np.where(bh_mass > 0, bh_mass, 1.0) - KAPPA * np.sqrt(density) * dt
    grown = np.where(inverse > 0, 1.0 / np.where(inverse > 0, inverse, 1.0), np.inf)
    return np.where(bh_mass > 0, grown, 0.0)


def binding_energy_limit(halo_mass, z, cosmology, h=0.6777, x0=X0):
    """
    Section 2.3: the black hole mass whose feedback energy, EPSILON M c^2, equals the binding energy of an NFW halo (Duffy et al.
    2008 concentration, 200 rho_crit, full sample) inside r = x R_vir with x = x0 (M/1e12)^(-1/3) (1+z)^(1/4), at most 1.
    The integral of G m(<r) dm / r is in closed form. Zero where there is no halo.
    """
    M = np.asarray(halo_mass, dtype=float)
    has = M > 0
    M = np.where(has, M, 1.0e12)
    conc = 5.71 * (M / (2.0e12 / h)) ** -0.084 * (1.0 + z) ** -0.47
    x = np.minimum(1.0, x0 * (M / 1.0e12) ** (-1.0 / 3.0) * (1.0 + z) ** 0.25)
    y = conc * x
    shape = 1.0 - (1.0 + np.log1p(y)) / (1.0 + y) - y ** 2 / (2.0 * (1.0 + y) ** 2)
    mu = np.log1p(conc) - conc / (1.0 + conc)
    R_vir = virial_radius_velocity(M * Msun_g, z, cosmology)[0]
    energy = G * (M * Msun_g) ** 2 / R_vir * conc * shape / mu ** 2
    return np.where(has, energy / (EPSILON * c ** 2) / Msun_g, 0.0)
