"""
Winds driven by star formation and by the black hole, and how they are taken from the gas.

Supernova wind. The gas expelled in a step is the star formation of the step times a mass loading eta_SN(z, M_halo), which
falls with halo mass and redshift (``supernova_mass_loading``), with a smooth step in stellar
metallicity (``metallicity_function``).

AGN wind. The hole radiates L = [epsilon / (1 - epsilon)] Mdot_BH c^2. In the momentum-driven case (King 2003) the wind
carries Mdot_w v = f_mom L / c at the velocity dispersion v = sigma of the halo, so

    Mdot_w = f_mom [epsilon / (1 - epsilon)] (c / sigma) Mdot_BH,        sigma = [(5 sqrt(2) / 2) G H(z) M_halo]^(1/3).

In the energy-driven case a fraction eps_w of L goes into the wind's kinetic energy, Mdot_w sigma^2 / 2 = eps_w L, which
loads the wind by 2 eps_w [epsilon / (1 - epsilon)] (c / sigma)^2.

A second, simpler AGN wind, a constant mass per unit black hole growth with an optional switch at M_BH = M_sigma
(``coupling_switch``), is used by the grid integrator.
"""
import numpy as np

from ..constants import Msun_g, Z_SUN, c
from .halo import isothermal_velocity_dispersion


def metallicity_function(stellar_metallicity, m=0.1, s=0.01, a=1, b=0.25):
    """
    Metallicity dependence of the mass loading: a smooth step from a (low metallicity) to b (high metallicity), centred on m with
    width s. stellar_metallicity is an absolute mass fraction; m and s are in units of Z_sun (constants.Z_SUN), so the step is
    centred on 0.1 Z_sun.
    """
    x = np.asarray(stellar_metallicity, dtype=float) / Z_SUN
    return np.exp(-np.logaddexp(0, -(x - m) / s)) * (b - a) + a


def supernova_mass_loading(redshift, halo_mass, stellar_metallicity, *, epsilon_p, pi_fid, mass_slope, redshift_slope, metallicity_step):
    """
    Gas mass the supernova wind removes per unit mass of stars formed (Menon et al.):
    epsilon_p pi_fid (10^11.5 / M_halo)^mass_slope (9 / (1 + z))^redshift_slope, times metallicity_function(Z_star) if
    metallicity_step. Halo mass in Msun. Zero for a halo with no mass (a not-yet-formed progenitor).
    """
    # 10**11.5/halo_mass diverges as halo_mass -> 0 and inf times a zero star formation rate is nan, so it is guarded here
    halo_mass = np.asarray(halo_mass, dtype=float)
    resolved = halo_mass > 0
    halo_mass_safe = np.where(resolved, halo_mass, 1.0)
    loading = (
        epsilon_p
        * pi_fid
        * ((10**11.5 / halo_mass_safe) ** mass_slope)
        * ((9 / (1 + redshift)) ** redshift_slope)
        * (metallicity_function(stellar_metallicity) if metallicity_step else 1.0)
    )
    return np.where(resolved, loading, 0.0)


def coupling_switch(bh_mass, m_sigma_mass, transition_width):
    """
    Thrust-against-weight switch for the AGN wind (King 2003, 2005): the wind couples weakly (momentum-driven, trapped near the
    hole) while M_BH < M_sigma and expels gas once M_BH >= M_sigma. Neither King nor Power, Zubovas, Nayakshin & King (2011) give a
    smooth interpolation, so the form is a modelling choice: a logistic function of log10(M_BH / M_sigma) with width
    transition_width in dex, 0 well below M_sigma and 1 well above. Zero where either mass is zero or less.
    """
    bh_mass = np.asarray(bh_mass, dtype=float)
    m_sigma_mass = np.asarray(m_sigma_mass, dtype=float)
    valid = (bh_mass > 0) & (m_sigma_mass > 0)
    log_ratio = np.log10(np.where(valid, bh_mass, 1.0) / np.where(valid, m_sigma_mass, 1.0))
    switch = np.exp(-np.logaddexp(0, -log_ratio / transition_width))      # a numerically stable logistic
    return np.where(valid, switch, 0.0)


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


# --- trial prescriptions (studies/feedback): not reachable from run_params ----------------------------------------------

E_SN_PER_STELLAR_MASS = 1.0e49 / Msun_g     # (cm/s)^2: one 1e51 erg supernova per 100 Msun of stars formed


def surface_density_loading(sigma_gas, z_gas_zsun, v_esc_cms, *, norm, sigma_slope, metal_slope, max_energy_fraction):
    """
    eta = norm (Sigma_gas / 10 Msun/pc^2)^-sigma_slope (Z_gas / 0.2 Zsun)^-metal_slope, no more than the loading that spends
    max_energy_fraction of the supernova energy on lifting the gas to v_esc. With no gas surface density, that limit.
    """
    cap = 2.0 * max_energy_fraction * E_SN_PER_STELLAR_MASS / v_esc_cms ** 2
    ok = sigma_gas > 0
    eta = norm * (np.where(ok, sigma_gas, 10.0) / 10.0) ** -sigma_slope * (np.maximum(z_gas_zsun, 1.0e-3) / 0.2) ** -metal_slope
    return np.where(ok, np.minimum(eta, cap), cap)


def energy_weight_unbinding(sn_energy, binding_energy, q_half):
    """Weight of energy driving, q / (q + q_half), with q = supernova energy over the binding energy of the gas."""
    q = sn_energy / np.where(binding_energy > 0, binding_energy, 1.0)
    q = np.where(binding_energy > 0, q, 0.0)
    return q / (q + q_half)


def energy_weight_density(sigma_gas, sigma_half):
    """Weight of energy driving, 1 / (1 + (Sigma_gas / sigma_half)^2): momentum driving in dense gas."""
    return 1.0 / (1.0 + (sigma_gas / sigma_half) ** 2)


def infall_wind_ratio(sfr, inflow_rate, v_c_cms, *, energy_fraction, wind_speed_cms=None):
    """
    Rate of energy (wind_speed_cms None) or momentum in a hot wind over that of the infall at v_c:
        energy    2 eps E_SN SFR / (Mdot_in v_c^2)          momentum  2 eps E_SN SFR / (v_wind Mdot_in v_c)
    sfr and inflow_rate in the same units; energy_fraction is the share of the supernova energy in the hot wind.
    """
    speed = v_c_cms if wind_speed_cms is None else wind_speed_cms
    return 2.0 * energy_fraction * E_SN_PER_STELLAR_MASS * sfr / (inflow_rate * speed * v_c_cms)


def mach_coupling(v_c_cms, *, eps_100, slope, eps_max):
    """min(eps_max, eps_100 (100 km/s / v_c)^slope): coupling that rises in shallow haloes, where a wind is more supersonic."""
    return np.minimum(eps_max, eps_100 * (1.0e7 / v_c_cms) ** slope)
