"""
Winds driven by star formation and by the black hole, and how they are taken from the gas.

Supernova wind. The gas expelled in a step is the star formation of the step times a mass loading eta_SN(z, M_halo), which
falls with halo mass and redshift (``ashvini.supernovae_feedback.mass_loading_factor``).

AGN wind. The hole radiates L = [epsilon / (1 - epsilon)] Mdot_BH c^2. In the momentum-driven case (King 2003) the wind
carries Mdot_w v = f_mom L / c at the velocity dispersion v = sigma of the halo, so

    Mdot_w = f_mom [epsilon / (1 - epsilon)] (c / sigma) Mdot_BH,        sigma = [(5 sqrt(2) / 2) G H(z) M_halo]^(1/3).

In the energy-driven case a fraction eps_w of L goes into the wind's kinetic energy, Mdot_w sigma^2 / 2 = eps_w L, which
loads the wind by 2 eps_w [epsilon / (1 - epsilon)] (c / sigma)^2.
"""
import numpy as np

from .. import supernovae_feedback as sn
from ..black_holes_growth import velocity_dispersion
from ..constants import G, Msun_g, c


def sn_wind_mass(eta_sn_scale, z_mid, halo_mass, stars_formed):
    """Gas mass (g) the supernova wind demands: eta_sn_scale eta_SN(z, M_halo) times the stars formed in the step (g)."""
    return eta_sn_scale * sn.mass_loading_factor(z_mid, halo_mass / Msun_g, 0.0) * stars_formed      # eta_SN takes Msun


def momentum_agn_wind_rate(bh_growth_rate, halo_mass, redshift, epsilon, f_mom=1.0):
    """(halo_mass in g, rates in g/s)
    
    Momentum-driven AGN outflow (King 2003): Mdot_out v_out = f_mom L / c with
    L = [epsilon/(1-epsilon)] Mdot_BH c^2 and v_out = sigma (isothermal), so the mass loading is
    f_mom [epsilon/(1-epsilon)] c / sigma. Zero for an unformed halo.
    """
    sigma = np.asarray(velocity_dispersion(halo_mass / Msun_g, redshift), dtype=float)  # cm/s (velocity_dispersion takes Msun)
    valid = sigma > 0
    load = f_mom * epsilon / (1.0 - epsilon) * c / np.where(valid, sigma, 1.0)
    return np.where(valid, load * np.asarray(bh_growth_rate, dtype=float), 0.0)


def momentum_agn_wind_rate_cosmo(bh_growth_rate, halo_mass, redshift, epsilon, cosmology, f_mom=1.0):
    """Same momentum-driven wind as ``momentum_agn_wind_rate`` with H(z) from ``cosmology``:
    sigma = [(5 sqrt(2) / 2) G H(z) M_halo]^(1/3), mass loading f_mom [eps / (1 - eps)] c / sigma. Halo mass in g, rates in g/s."""
    halo_mass = np.asarray(halo_mass, dtype=float)
    resolved = halo_mass > 0
    M_g = np.where(resolved, halo_mass, Msun_g)
    sigma = (2.5 * np.sqrt(2) * G * cosmology.H_per_s(redshift) * M_g) ** (1.0 / 3.0)
    sigma = np.where(resolved, sigma, 0.0)
    valid = sigma > 0
    load = f_mom * epsilon / (1.0 - epsilon) * c / np.where(valid, sigma, 1.0)
    return np.where(valid, load * np.asarray(bh_growth_rate, dtype=float), 0.0)


def agn_wind_mass(bh_growth_rate, halo_mass, z_mid, dt, *, cosmology, epsilon, f_mom, mode, eps_w):
    """
    Gas mass (g) the AGN wind demands in a time dt (s) for a black hole growth rate (g/s); halo mass in g.
    ``mode`` is 'momentum' or 'energy'; ``cosmology`` is a PaperCosmology, or None for the frozen mixed cosmology.
    """
    if cosmology is None:
        w = momentum_agn_wind_rate(bh_growth_rate, halo_mass, z_mid, epsilon, f_mom)
        sigma = np.asarray(velocity_dispersion(halo_mass / Msun_g, z_mid), dtype=float)       # cm/s (takes Msun)
    else:
        w = momentum_agn_wind_rate_cosmo(bh_growth_rate, halo_mass, z_mid, epsilon, cosmology, f_mom)
        Mg = np.where(halo_mass > 0, halo_mass, Msun_g)
        sigma = np.where(halo_mass > 0, (2.5 * np.sqrt(2) * G * cosmology.H_per_s(z_mid) * Mg) ** (1.0 / 3.0), 0.0)
    if mode == "energy":
        ok = sigma > 0
        load = 2.0 * eps_w * epsilon / (1.0 - epsilon) * (c / np.where(ok, sigma, 1.0)) ** 2
        w = np.where(ok, load * np.asarray(bh_growth_rate, dtype=float), 0.0)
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
