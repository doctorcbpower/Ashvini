"""
Winds driven by star formation and by the black hole, and how they are taken from the gas.

Supernova wind. The gas expelled in a step is the star formation of the step times a mass loading eta_SN(z, M_halo), which
falls with halo mass and redshift (``ashvini.supernovae_feedback.mass_loading_factor``, evaluated by the caller).

AGN wind. The hole radiates L = [epsilon / (1 - epsilon)] Mdot_BH c^2. In the momentum-driven case (King 2003) the wind
carries Mdot_w v = f_mom L / c at the velocity dispersion v = sigma of the halo, so

    Mdot_w = f_mom [epsilon / (1 - epsilon)] (c / sigma) Mdot_BH,        sigma = [(5 sqrt(2) / 2) G H(z) M_halo]^(1/3).

In the energy-driven case a fraction eps_w of L goes into the wind's kinetic energy, Mdot_w sigma^2 / 2 = eps_w L, which
loads the wind by 2 eps_w [epsilon / (1 - epsilon)] (c / sigma)^2.
"""
import numpy as np

from ..constants import c
from .halo import isothermal_velocity_dispersion


def sn_wind_mass(eta_sn_scale, mass_loading, stars_formed):
    """Gas mass (g) the supernova wind demands: eta_sn_scale times the mass loading eta_SN(z, M_halo) times the stars formed in the step (g)."""
    return eta_sn_scale * mass_loading * stars_formed


def momentum_agn_wind_rate(bh_growth_rate, halo_mass, H_per_s, epsilon, f_mom=1.0):
    """
    Momentum-driven AGN outflow (King 2003): Mdot_out v_out = f_mom L / c with L = [epsilon/(1-epsilon)] Mdot_BH c^2 and
    v_out = sigma (isothermal, see processes.halo.isothermal_velocity_dispersion), so the mass loading is
    f_mom [epsilon/(1-epsilon)] c / sigma. Halo mass in g, H(z) in 1/s, rates in g/s. Zero for an unformed halo.
    """
    sigma = isothermal_velocity_dispersion(halo_mass, H_per_s)
    valid = sigma > 0
    load = f_mom * epsilon / (1.0 - epsilon) * c / np.where(valid, sigma, 1.0)
    return np.where(valid, load * np.asarray(bh_growth_rate, dtype=float), 0.0)


def agn_wind_mass(bh_growth_rate, halo_mass, H_per_s, dt, *, epsilon, f_mom, mode, eps_w):
    """
    Gas mass (g) the AGN wind demands in a time dt (s) for a black hole growth rate (g/s); halo mass in g, H(z) in 1/s.
    ``mode`` is 'momentum' or 'energy'.
    """
    if mode == "energy":
        sigma = isothermal_velocity_dispersion(halo_mass, H_per_s)
        ok = sigma > 0
        load = 2.0 * eps_w * epsilon / (1.0 - epsilon) * (c / np.where(ok, sigma, 1.0)) ** 2
        w = np.where(ok, load * np.asarray(bh_growth_rate, dtype=float), 0.0)
    else:
        w = momentum_agn_wind_rate(bh_growth_rate, halo_mass, H_per_s, epsilon, f_mom)
    return w * dt


def take_from_gas(wind_demand, gas_gal, gas_nuc):
    """
    Remove the winds from the gas, from both reservoirs in proportion to their mass and never more than the gas present.

    Returns (take, keep, share, capped): the mass removed, the fraction of each reservoir that stays, the fraction of the
    demand that could be met, and whether the demand exceeded the gas (the wind was limited by the supply).
    """
    pool = gas_gal + gas_nuc
    take = np.minimum(wind_demand, pool)
    keep = np.where(pool > 0, 1.0 - take / np.where(pool > 0, pool, 1.0), 1.0)
    share = np.where(wind_demand > 0, take / np.where(wind_demand > 0, wind_demand, 1.0), 0.0)
    capped = wind_demand > pool
    return take, keep, share, capped
