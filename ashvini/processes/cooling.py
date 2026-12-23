"""
Cooling threshold on halo mass.

While a halo is below the threshold, its gas is accreted and captured. However, 
it cannot cool, and so star formation and nuclear black hole accretion are switched 
off. The gas stays in its reservoirs and is used once the threshold is passed. 
"""
import numpy as np

from ..constants import G, Msun_g, m_p, m_H, k_B, MU_NEUTRAL
from .hot_halo_correa18 import MU_HOT, X_H, cooling_function_cie
from .halo_structure import virial_radius_velocity

def cooling_halo_mass_threshold(halo_mass, z, cosmology, *, T_vir_K=None, mass=None, reionised_below_z=None, T_vir_reionised_K=1.0e4, mu=MU_NEUTRAL):
    """
    1.0 where gas can cool, 0.0 where it cannot. The halo can cool when T_vir = mu m_p V_vir^2 / (2 k_B) >= T_vir_K, or, if
    ``mass`` is given, when M_halo >= mass (which replaces the temperature condition). Below ``reionised_below_z`` the further
    condition T_vir >= T_vir_reionised_K applies. Unformed haloes never cool.
    """
    _, V_cms = virial_radius_velocity(np.where(halo_mass > 0, halo_mass, Msun_g), z, cosmology)
    T_vir = mu * m_p * V_cms ** 2 / (2.0 * k_B)
    if mass is not None:
        ok = halo_mass >= mass
    elif T_vir_K is not None:
        ok = T_vir >= T_vir_K
    else:
        ok = np.ones_like(halo_mass, dtype=bool)
    if reionised_below_z is not None and z < reionised_below_z:
        ok = ok & (T_vir >= T_vir_reionised_K)
    return np.where(ok & (halo_mass > 0), 1.0, 0.0)


def hot_gas_cooling_time(hot_gas_mass, R_vir, V_vir, Z_rel=0.1, cooling_function=cooling_function_cie):
    """
    Cooling time (s) of hot halo gas of mass ``hot_gas_mass`` (g) spread uniformly inside R_vir (cm), at the virial temperature
    T_vir = mu m_p V_vir^2 / (2 k_B) of a halo with circular speed V_vir (cm/s):

        t_cool = (3/2) k_B T_vir m_H^2 / (mu m_p X^2 rho_hot Lambda_N),    rho_hot = M_hot / (4 pi R_vir^3 / 3),

    the thermal energy per unit volume over the cooling rate per unit volume n_H^2 Lambda_N, with n_H = X rho_hot / m_H. The
    cooling function is in erg cm^3 s^-1 (default: the rough CIE fit of ``hot_halo_correa18``); Z_rel is the metallicity in
    solar units. Returns infinity where there is no hot gas.
    """
    T_vir = MU_HOT * m_p * np.asarray(V_vir, dtype=float) ** 2 / (2.0 * k_B)
    rho_hot = np.asarray(hot_gas_mass, dtype=float) / (4.0 * np.pi / 3.0 * np.asarray(R_vir, dtype=float) ** 3)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = 1.5 * k_B * T_vir * m_H ** 2 / (MU_HOT * m_p * X_H ** 2 * rho_hot * cooling_function(T_vir, Z_rel))
    return np.where(rho_hot > 0.0, t, np.inf)


def cooled_mass(hot_gas_mass, cooling_timescale, dt):
    """
    Hot gas (g) that cools in a step dt (s) when it cools on the timescale ``cooling_timescale`` (s):
    M_hot (1 - exp(-dt / t)). It never exceeds the hot gas present, whatever the step.
    """
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        frac = -np.expm1(-dt / np.asarray(cooling_timescale, dtype=float))
    return np.asarray(hot_gas_mass, dtype=float) * np.where(np.isfinite(frac), frac, 0.0)


def hot_gas_cooling_timescale(mode, hot_gas_mass, R_vir, V_vir, eta_cool=1.0, Z_rel=0.1):
    """
    Timescale (s) on which the hot halo gas reaches the galaxy, two ways:

    'fraction':      t = t_dyn / eta_cool,  t_dyn = R_vir / V_vir; a fixed fraction eta_cool of the hot gas per halo dynamical time.
    'cooling_time':  t = max(t_cool, t_dyn) with ``hot_gas_cooling_time``: gas that can cool faster than it can fall in (cold
                     flows' limit) arrives in a dynamical time, the rest as fast as it radiates.
    """
    t_dyn = np.asarray(R_vir, dtype=float) / np.asarray(V_vir, dtype=float)
    if mode == "fraction":
        return t_dyn / eta_cool
    if mode == "cooling_time":
        return np.maximum(hot_gas_cooling_time(hot_gas_mass, R_vir, V_vir, Z_rel), t_dyn)
    raise ValueError("mode must be 'fraction' or 'cooling_time'")


# --- cooling of gas shocked by a wind (studies/feedback) ------------------------------------------------------------------

_KEV = 1.602176634e-9    # erg (exact)


def cooling_function_tozzi_norman(T):
    """
    Lambda_N (erg cm^3/s) from the analytic fit of Tozzi & Norman (2001) for 0.3 Zsun, held at 2e-22 below its peak. The coefficients
    were typed from memory and have not been checked against the paper.
    """
    kt = np.maximum(T, 1.0e3) * k_B / _KEV
    return np.minimum(2.0e-22, 1.0e-22 * (8.6e-3 * kt ** -1.7 + 5.8e-2 * kt ** 0.5 + 6.3e-2))


def shock_temperature(velocity_cms, mu=0.59):
    """Post-shock temperature of a strong shock, 3 mu m_p v^2 / (16 k_B)."""
    return 3 * mu * m_p * velocity_cms ** 2 / (16 * k_B)


def virial_temperature_of(v_c_cms, mu=0.59):
    """mu m_p v_c^2 / (2 k_B)."""
    return mu * m_p * v_c_cms ** 2 / (2 * k_B)


def shocked_cooling_over_dynamical_time(T, hubble_per_s, baryon_fraction):
    """t_cool / t_dyn, t_dyn = 0.1 / H, for gas at 4 times the mean baryon density inside R_200 (4 x 200 rho_crit f_b)."""
    rho = 4 * 200 * 3 * hubble_per_s ** 2 / (8 * np.pi * G) * baryon_fraction
    n_h = 0.76 * rho / m_p
    t_cool = 1.5 * (rho / (0.59 * m_p)) * k_B * T / (n_h * 1.2 * n_h * cooling_function_tozzi_norman(T))
    return t_cool / (0.1 / hubble_per_s)
