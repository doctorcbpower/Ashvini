"""
Molecular hydrogen in an exponential gas disc, and the H2 fraction of Gnedin & Draine (2014), with the corrected equations of their 2016
erratum, as used by Kravtsov & Manwadkar (2022, eqs 16-24 and 29-30).

    R = Sigma_H2 / Sigma_HI = (Sigma_g / Sigma_R1)^alpha,     Sigma_R1 = (50 Msun/pc^2 / g) u^0.5 / (1 + 1.69 u^0.5)
    g = (D_MW^2 + D_*^2)^0.5 (D_* = 0.17),   u = 0.001 + 0.1 U_MW,   alpha = 0.5 + 1 / [1 + (U_MW D_MW^2 / 600)^0.5]
    f_H2 = R / (1 + R),                      M_H2(<r) = 2 pi int_0^r f_H2(Sigma_g) Sigma_g r' dr'

D_MW is the dust abundance and U_MW the far-ultraviolet field, both in units of the Milky Way's. The gas beyond the radius where
Sigma_g falls to the self-shielding threshold is ionised and holds no H2.
"""
import numpy as np

D_STAR = 0.17
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(32)


def h2_fraction_gd14(sigma_gas, dust_mw, u_mw):
    """f_H2 = Sigma_H2 / (Sigma_HI + Sigma_H2) for gas surface density sigma_gas (Msun/pc^2)."""
    g = np.sqrt(np.square(dust_mw) + D_STAR ** 2)
    root_u = np.sqrt(0.001 + 0.1 * np.asarray(u_mw, dtype=float))
    sigma_r1 = 50.0 / g * root_u / (1.0 + 1.69 * root_u)
    alpha = 0.5 + 1.0 / (1.0 + np.sqrt(np.asarray(u_mw, dtype=float) * np.square(dust_mw) / 600.0))
    ratio = np.power(np.maximum(sigma_gas, 0.0) / sigma_r1, alpha)
    return ratio / (1.0 + ratio)


def h2_mass_within(radius_kpc, gas_mass, scale_length_kpc, dust_mw, u_mw, sigma_threshold):
    """
    H2 mass (Msun) inside radius_kpc (np.inf: the whole disc) of an exponential disc of gas_mass (Msun) and scale length
    scale_length_kpc. sigma_threshold (Msun/pc^2) is the self-shielding surface density. Arrays broadcast together.
    """
    r_d = np.asarray(scale_length_kpc, dtype=float)
    valid = (r_d > 0) & (np.asarray(gas_mass, dtype=float) > 0)
    safe = np.where(valid, r_d, 1.0)
    sigma0 = np.where(valid, gas_mass, 0.0) / (2.0 * np.pi * (safe * 1.0e3) ** 2)                       # Msun/pc^2
    x_hi = np.log(np.maximum(sigma0 / sigma_threshold, 1.0))                                            # R_HI / R_d
    x_max = np.minimum(x_hi, np.asarray(radius_kpc, dtype=float) / safe)
    x = 0.5 * x_max[..., None] * (_NODES + 1.0)
    f = h2_fraction_gd14(sigma0[..., None] * np.exp(-x), np.asarray(dust_mw)[..., None], np.asarray(u_mw)[..., None])
    integral = 0.5 * x_max * np.sum(_WEIGHTS * f * np.exp(-x) * x, axis=-1)
    return np.where(valid, np.asarray(gas_mass, dtype=float) * integral, 0.0)
