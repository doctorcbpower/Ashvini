"""
Black hole growth: how much gas the hole is offered, and how much of that it can take.

The supply A (g/s) is set by how the nucleus feeds the hole, either from the free-fall rate of the nuclear gas or from
gravitational torques. The hole then grows at the lower of the supply and the Eddington rate kappa M, where

    kappa = [(1 - epsilon) / epsilon] 4 pi G m_p / (sigma_T c)

is the inverse e-folding time (50 Myr for epsilon = 0.1).
"""
import numpy as np

from ..constants import G, Msun_g, c, m_p, pc_cm, sigma_thomson, yr_s


def inverse_eddington_time():
    """4 pi G m_p / (sigma_T c) in 1/s: the e-folding rate of Eddington-limited growth at unit radiative efficiency (1 / 0.45 Gyr)."""
    return 4.0 * np.pi * G * m_p / (sigma_thomson * c)


def eddington_rate_per_unit_mass(epsilon):
    """kappa in 1/s for radiative efficiency epsilon."""
    return float(((1.0 - epsilon) / epsilon) * 4.0 * np.pi * G * m_p / (sigma_thomson * c))


def strict_eddington_step(M0, A, kappa, dt):
    """
    Exact update of dM/dt = min(A, kappa M) over dt for constant A and kappa: strict Eddington-limited
    growth with supply limit A. Growth is exponential while kappa M < A and linear at rate A afterwards.
    Note that ``bh_growth_step_slimdisk(..., r_crit=1)`` is NOT this: with r_crit = 1 it returns the raw supply.
    """
    M0 = np.asarray(M0, dtype=float)
    A = np.asarray(A, dtype=float)
    has_supply = A > 0
    A_s = np.where(has_supply, A, 1.0)
    supply_limited = kappa * M0 >= A_s
    positive = M0 > 0
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        t_star = np.where(positive, np.log(A_s / (kappa * np.where(positive, M0, 1.0))) / kappa, np.inf)
        grown = np.where(t_star >= dt, M0 * np.exp(kappa * dt), A_s / kappa + A_s * (dt - t_star))
    out = np.where(supply_limited, M0 + A_s * dt, np.where(positive, grown, M0))
    return np.where(has_supply, out, M0)


def free_fall_supply(gas_nuc, inv_t_ff_nuc, eta_acc):
    """Supply eta_acc M_gas,nuc / t_ff: a fixed fraction of the nuclear gas per free-fall time (g/s)."""
    return eta_acc * gas_nuc * inv_t_ff_nuc


def torque_supply_rate(M_gas, M_star, M_bh, R0_cm, eps_T=0.5, f_d=1.0, eps_rad=0.1):
    """Gravitational-torque BH supply in g/s (Hopkins & Quataert 2011, in the form of Angles-Alcazar+2013, 2015, 2017):
        (1 - eps_rad) eps_T f_d^(5/2) (M_BH/1e8 Msun)^(1/6) (M_d/1e9 Msun) (R0/100 pc)^(-3/2) / (1 + f_0/f_gas)   Msun/yr,
    with M_d = f_d (M_gas + M_star), f_gas = M_gas/M_d and f_0 = 0.31 f_d^2 (M_d/1e9 Msun)^(-1/3). The fit is written in
    solar masses, so the masses are divided by Msun_g inside and the rate multiplied by Msun_g / yr. Zero where M_gas, M_d or
    M_BH is zero."""
    M_gas, M_star, M_bh = (np.asarray(x, dtype=float) for x in (M_gas, M_star, M_bh))
    M_d = f_d * (M_gas + M_star)
    ok = (M_d > 0) & (M_gas > 0) & (M_bh > 0)
    Md9 = np.where(ok, M_d, Msun_g) / (1e9 * Msun_g)
    f_gas = np.where(ok, M_gas, 1.0) / np.where(ok, M_d, 1.0)
    f_0 = 0.31 * f_d ** 2 * Md9 ** (-1.0 / 3.0)
    rate_yr = eps_T * f_d ** 2.5 * (np.where(ok, M_bh, Msun_g) / (1e8 * Msun_g)) ** (1.0 / 6.0) * Md9 * (R0_cm / (100.0 * pc_cm)) ** (-1.5) / (1.0 + f_0 / f_gas)
    return np.where(ok, (1.0 - eps_rad) * rate_yr * Msun_g / yr_s, 0.0)


def unretained_gas(bh_growth, nuclear_gas_left, feeding, torque_unretained, torque_retention):
    """
    Inflow that the torque model drives towards the hole but the hole does not keep, (1 / retention - 1) dM_BH, limited to the
    nuclear gas left. Zero unless the torque feeding is used with an option other than 'ignore'.
    """
    if feeding != "torque" or torque_unretained == "ignore":
        return np.zeros_like(bh_growth)
    return np.minimum(bh_growth * (1.0 / torque_retention - 1.0), nuclear_gas_left)
