"""
Hot-halo suppression of baryonic inflow following Correa et al. (2018, MNRAS 478, 255; Paper II, building on
Correa et al. 2018, MNRAS 473, 538; Paper I).

Their model for the gas accretion rate onto the central galaxy is (their eq. 15)

    Mdot_gas,galaxy = eps * [ f_acc,hot * (r_cool / R200) + f_acc,cold ] * Mdot_gas,halo ,

where f_acc,hot(M200) is the fraction of the gas accreted by the halo that is shock heated (their eq. 10, a logistic
function of log10 M200 that is 0.5 at M200 = 10**11.85 Msun), f_acc,cold = 1 - f_acc,hot, and r_cool is the radius within
which the hot gas can cool. Here the bracket is used as the suppression factor of the inflow,

    zeta_ch(M200, z) = f_acc,cold + f_acc,hot * r_cool / R200 ,

in place of the redshift-independent step in ``paper_reservoir.cold_hot_mode_suppression``. The normalisation eps = 0.3,
which stands for the intra-halo feedback of EAGLE, is not included: Ashvini removes gas with its own supernova and AGN winds.

The cooling radius is found as in their eqs. (16)-(18) by equating the heating rate of the hot halo with its cooling rate:

    Gamma_heat = (3/2) (k_B T_vir / mu m_p) f_b Mdot200 [ (2/3) f_hot + f_acc,hot ]      (accretion shocks)
    Gamma_cool(r) = M_hot Lambda_vol(r) / rho_hot(r) = M_hot X^2 rho_hot(r) Lambda_N(T_vir, Z) / m_H^2

with f_hot = M_hot / (f_b M200) from their eq. (18). They use hot gas density profiles measured in EAGLE and cooling rates
from Wiersma et al. (2009). Neither is available here, so two approximations are made, both replaceable:

  1. The hot gas density is a power law rho = rho_200 (r / R200)**gamma normalised to M_hot inside R200. ``slope="paper"``
     takes gamma from the values they quote (-2 at 10**11.7, -0.86 at 10**12.7, -0.94 at 10**13.1, -1.7 at 10**13.9 Msun,
     interpolated in log mass); ``slope=-2`` is isothermal.
  2. Lambda_N(T, Z) = Lambda_H+He(T) + (Z / Zsun) Lambda_Z(T) is a rough collisional-ionisation-equilibrium fit
     (bremsstrahlung ~ T^0.5 at high T, a power-law line-cooling tail below 1e7 K), good to a factor of order two between
     1e5 and 1e8 K. Pass ``cooling_function(T_K, Z_rel)`` in erg cm^3 s^-1 to use a tabulated function instead.

All fits for f_acc,hot and f_hot are to EAGLE at z = 0 (Paper I) and are used here at all redshifts; their model is
stated to work for z = 0-4. Use at z = 5 is an extrapolation.
"""
import numpy as np

K_B = 1.380649e-16          # erg / K
M_P = 1.6726219e-24         # g
M_H = 1.6735575e-24         # g
MSUN = 1.98841e33           # g
GYR = 3.15576e16            # s
X_H = 0.752                 # hydrogen mass fraction
MU_HOT = 0.59               # mean molecular weight of ionised gas
F_B = 0.157                 # universal baryon fraction

# Hot-gas density slope measured between 0.15 R200 and R200 (Correa et al. 2018, Section 4.2)
_SLOPE_LOGM = np.array([11.7, 12.7, 13.1, 13.9])
_SLOPE_VAL = np.array([-2.0, -0.86, -0.94, -1.7])


def f_cold_waterval25(M_vir_msun, z):
    """
    Cold fraction of the gas accreted onto haloes, Waterval, Cannarozzo & Macciò (2025, MNRAS 537, 2726), eqs. (10)-(11):
    a double sigmoid in log10 M_vir, S1 at z below z_tau = 1.23 (critical mass near 6.8e11, nearly constant) and S2 above
    (critical mass 10**(10.94 + 1.69 log10(1+z)), rising with redshift), blended by tau = 1 / (1 + exp(10 (z - 1.23))).
    Fitted to the HELLO and NIHAO simulations, with the Tmax criterion at R_vir; the stated range is log M_vir 10.5-13 and
    z = 0-5, with the data themselves reaching z of about 4. The slope hyperparameter kappa_z,1 is very uncertain
    (2.4 with +3.0, -4.2), which matters below z_tau only.
    """
    logM = np.log10(np.asarray(M_vir_msun, dtype=float))
    lz = np.log10(1.0 + np.asarray(z, dtype=float))
    k1, k2 = -3.60 + 2.40 * lz, -2.65 + 1.50 * lz
    lMc1, lMc2 = 11.83 - 0.18 * lz, 10.94 + 1.69 * lz
    tau = 1.0 / (1.0 + np.exp(10.0 * (np.asarray(z, dtype=float) - 1.23)))
    S1 = 1.0 / (1.0 + np.exp(-k1 * (logM - lMc1)))
    S2 = 1.0 / (1.0 + np.exp(-k2 * (logM - lMc2)))
    return tau * S1 + (1.0 - tau) * S2


def f_acc_hot(M200_msun, z=0.0, dx0_dz=0.0, model="correa18"):
    """
    Fraction of the gas accreted by the halo that is shock heated (Correa+18 eq. 10); 0.5 at log10 M200 = 11.85.
    Eq. 10 is a mass-only fit to z = 0, although Section 3.2 states that the hot fraction at fixed mass falls with redshift
    (about 0.7 at z = 0, 0.5 at z = 1 and 0.2 at z = 2 for 1e12 Msun). ``model='waterval25'`` instead returns 1 - f_cold from ``f_cold_waterval25`` (redshift dependent, fitted to z of about 4).
    ``dx0_dz`` shifts the logistic midpoint, in dex, per
    unit redshift: 0 (default) is eq. 10 as printed; 0.235 reproduces the three values just quoted (midpoint 11.85, 12.0,
    12.3 at z = 0, 1, 2). Using it above z = 2 is an extrapolation of three numbers and should be treated as one.
    """
    if model == "waterval25":
        return 1.0 - f_cold_waterval25(M200_msun, z)
    if model != "correa18":
        raise ValueError("model must be 'correa18' or 'waterval25'")
    x = np.log10(np.asarray(M200_msun, dtype=float) / 1e12)
    return 1.0 / (np.exp(-4.3 * (x + 0.15 - dx0_dz * np.asarray(z, dtype=float))) + 1.0)


def f_hot_gas(M200_msun):
    """Hot gas mass in units of f_b M200 (Correa+18 eq. 18, fit to EAGLE at z = 0)."""
    x = np.log10(np.asarray(M200_msun, dtype=float) / 1e12)
    return 10.0 ** (-0.8 + 0.5 * x - 0.05 * x ** 2)


def hot_gas_slope(M200_msun):
    """Logarithmic slope of the hot gas density, interpolated in log mass from the values quoted by Correa+18."""
    return np.interp(np.log10(np.asarray(M200_msun, dtype=float)), _SLOPE_LOGM, _SLOPE_VAL)


def cooling_function_cie(T_K, Z_rel=0.1):
    """
    Rough CIE cooling function Lambda_N(T, Z) in erg cm^3 s^-1, defined so that the cooling rate per volume is n_H^2 Lambda_N.
    Lambda_N = Lambda_H+He + Z_rel Lambda_Z with Lambda_H+He = 1.4e-27 T^0.5 + 4e-24 (T/1e6)^-1 (bremsstrahlung plus the
    primordial line tail) and Lambda_Z = 7e-23 (T/1e6)^-0.7 (metal lines, solar). Temperatures are clipped to 1e5-1e9 K.
    This is an approximation written from the general shape of the Sutherland & Dopita (1993) curves, not a table.
    """
    T = np.clip(np.asarray(T_K, dtype=float), 1e5, 1e9)
    lam_prim = 1.4e-27 * np.sqrt(T) + 4e-24 * (T / 1e6) ** (-1.0)
    lam_metal = 7e-23 * (T / 1e6) ** (-0.7)
    return lam_prim + Z_rel * lam_metal


def cooling_radius_ratio(M200_msun, mdot200_msun_per_gyr, R200_cm, V_vir_cms, Z_hot=0.1, slope="paper",
                         cooling_function=None, f_b=F_B, z=0.0, dx0_dz=0.0, hot_fraction="correa18"):
    """
    r_cool / R200 from heating = cooling (see the module docstring). Returns 1 where the halo has no heating (no growth) or
    cooling is fast enough that the whole hot halo cools, and a small positive value where heating dominates.
    ``mdot200_msun_per_gyr`` is the halo mass growth rate (Msun/Gyr).
    """
    cooling_function = cooling_function_cie if cooling_function is None else cooling_function
    M = np.asarray(M200_msun, dtype=float)
    gam = hot_gas_slope(M) if isinstance(slope, str) and slope == "paper" else np.full_like(M, float(slope))
    fh, fa = f_hot_gas(M), f_acc_hot(M, z, dx0_dz, hot_fraction)
    M_hot_g = fh * f_b * M * MSUN
    T = MU_HOT * M_P * np.asarray(V_vir_cms, dtype=float) ** 2 / (2.0 * K_B)
    mdot_g_s = np.maximum(np.asarray(mdot200_msun_per_gyr, dtype=float), 0.0) * MSUN / GYR
    heat = 1.5 * K_B * T / (MU_HOT * M_P) * f_b * mdot_g_s * ((2.0 / 3.0) * fh + fa)
    lam = cooling_function(T, Z_hot)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        q = heat * M_H ** 2 * 4.0 * np.pi * np.asarray(R200_cm, dtype=float) ** 3 / ((3.0 + gam) * M_hot_g ** 2 * X_H ** 2 * lam)
        s = np.exp(np.log(np.maximum(q, 1e-300)) / gam)       # q = s**gam, gam < 0
    s = np.where(np.isfinite(s), s, 1.0)
    return np.clip(s, 1e-4, 1.0)


def zeta_correa18(M200_msun, mdot200_msun_per_gyr, R200_cm, V_vir_cms, z=0.0, dx0_dz=0.0, hot_fraction="correa18", **kwargs):
    """Suppression factor f_cold + f_hot r_cool / R200 (between f_cold and 1)."""
    fa = f_acc_hot(M200_msun, z, dx0_dz, hot_fraction)
    s = cooling_radius_ratio(M200_msun, mdot200_msun_per_gyr, R200_cm, V_vir_cms, z=z, dx0_dz=dx0_dz, hot_fraction=hot_fraction, **kwargs)
    return (1.0 - fa) + fa * s
