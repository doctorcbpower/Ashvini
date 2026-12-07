# REFERENCE COPY, NOT FOR NEW WORK. This is the original single-block loop of ashvini/reservoir_stock_v2.py (as committed in
# 4844a65, with only the relative imports changed). It is kept as the oracle for tests/test_reservoir_refactor.py, which
# checks that ashvini.reservoir reproduces it for every switch. Do not edit it. Delete it once the comparison values are
# stored in tests/reference_outputs.
"""
Revised Minimal Viable Model (MVM v2): ``ashvini.reservoir_stock`` with three switchable changes.

The frozen model in ``ashvini/reservoir_stock.py`` (SHA-256 31c701dd...) is NOT modified. This module copies its
integration loop line by line and adds three options, each of which removes an approximation identified in
``model-verification-audit-2026-11-14.md`` (High-Redshift-Black-Hole-Growth paper folder):

1. ``dm_nuclear`` : include the NFW dark matter inside R_nuc in the enclosed mass used for the nuclear capture threshold
   and the nuclear free-fall time, M_enc(R_nuc) = M_DM,NFW(<R_nuc) + M_BH + M_gas,nuc + M_star,nuc. The frozen model
   omits it although it exceeds the nuclear baryonic mass of a light seed by orders of magnitude, and the paper's own
   test showed that this changes the light-seed regime. Same NFW profile (concentration c_nfw, dark fraction 1 - f_b)
   as the galaxy-scale term.
2. ``inflow``     : "rate" is the frozen scheme (GRUMPY spline rate multiplied by the step). "conservative" delivers in each
   step the mass the halo actually gained on the integration grid, so that the cumulative baryon inflow equals
   f_b times the halo mass gained (times the suppression factors) by construction. The rate scheme was measured to
   over-deliver by a median of 17 per cent at 3e10 Msun on merger trees (it is exact on smooth histories).
3. ``cosmology``  : None keeps the frozen mixture (cosmic time and H(z) in sigma_h from the astropy Planck18 tables, halo
   structure from H0 = 67.8, Omega_m = 0.308). A ``PaperCosmology`` instance uses that one flat LCDM cosmology for the
   time axis, the tree interpolation, the virial quantities and sigma_h. The two differ by 4.4 Myr in the duration of
   the z = 25 to 5 run, about 0.09 e-folds of Salpeter growth.

With ``dm_nuclear=False, inflow="rate", cosmology=None`` (``LEGACY``) the results are identical to the frozen model
(tests/test_reservoir_stock_v2.py asserts this to machine precision). Everything else, including the order of operations
within a step and all parameter defaults, is unchanged; the docstring of ``reservoir_stock.py`` describes it.

The public defaults of ``run_reservoir_v2`` and ``critical_seed_v2`` are the REVISED physics (all three changes on).
"""

import numpy as np
from scipy.special import ndtr

from .. import black_holes_growth_slimdisk as bh_slimdisk
from .. import supernovae_feedback as sn
from ..constants import G, Msun_g, pc_cm, c, Gyr_s
from ..paper_reservoir import (
    F_B_FIDUCIAL, M_HOT_FIDUCIAL, PHI_COLDHOT_FIDUCIAL, LAMBDA_MEDIAN_FIDUCIAL,
    OMEGA_M_FIDUCIAL, OMEGA_LAMBDA_FIDUCIAL,
    virial_radius_velocity, uv_suppression_mass_only, cold_hot_mode_suppression,
)
from ..paper_reservoir_params import PAPER_PARAMS
from ..hot_halo_correa18 import zeta_correa18
from ..utils import time_at_z as _time_at_z_planck18
from ..reservoir_stock import (
    strict_eddington_step, momentum_agn_wind_rate, median_specific_angular_momentum, nfw_dark_matter_mass,
    ln_jthresh, star_formation_demand, nuclear_transfer, _settle, target_residual,
)

LEGACY = dict(dm_nuclear=False, inflow="rate", cosmology=None)


# ---------------------------------------------------------------------------------------------------------------
# One flat LCDM cosmology for the whole calculation
# ---------------------------------------------------------------------------------------------------------------
class PaperCosmology:
    """
    Flat matter + Lambda cosmology (no radiation) with closed-form cosmic time.

    t(z) = 2 / (3 H0 sqrt(OL)) * arcsinh( sqrt(OL / Om) (1 + z)^(-3/2) ), which inverts to
    1 + z = [ sqrt(Om / OL) sinh(3 H0 sqrt(OL) t / 2) ]^(-2/3).
    Defaults are the cosmology of the merger trees and the virial quantities (Menon & Power 2024).
    """

    def __init__(self, omega_m=OMEGA_M_FIDUCIAL, omega_lambda=OMEGA_LAMBDA_FIDUCIAL, H0_km_s_mpc=67.8):
        if abs(omega_m + omega_lambda - 1.0) > 1e-9:
            raise ValueError("PaperCosmology is flat: omega_m + omega_lambda must equal 1")
        self.omega_m, self.omega_lambda, self.H0_km_s_mpc = float(omega_m), float(omega_lambda), float(H0_km_s_mpc)
        self.H0_per_s = self.H0_km_s_mpc * 1.0e5 / (1.0e6 * pc_cm)       # km/s/Mpc -> 1/s
        self.H0_per_Gyr = self.H0_per_s * Gyr_s

    def H_per_s(self, z):
        return self.H0_per_s * np.sqrt(self.omega_m * (1.0 + np.asarray(z, dtype=float)) ** 3 + self.omega_lambda)

    def time_at_z(self, z):
        """cosmic time in Gyr"""
        x = np.sqrt(self.omega_lambda / self.omega_m) * (1.0 + np.asarray(z, dtype=float)) ** -1.5
        return 2.0 / (3.0 * self.H0_per_Gyr * np.sqrt(self.omega_lambda)) * np.arcsinh(x)

    def z_at_time(self, t_gyr):
        arg = 1.5 * self.H0_per_Gyr * np.sqrt(self.omega_lambda) * np.asarray(t_gyr, dtype=float)
        return (np.sqrt(self.omega_m / self.omega_lambda) * np.sinh(arg)) ** (-2.0 / 3.0) - 1.0

    def __repr__(self):
        return f"PaperCosmology(omega_m={self.omega_m}, omega_lambda={self.omega_lambda}, H0={self.H0_km_s_mpc})"


def uniform_time_grid(z_start=25.0, z_end=5.0, n_steps=801, cosmology=None):
    """Redshifts of n_steps nodes uniform in cosmic time from z_start to z_end, in the given cosmology (None: Planck18 tables,
    as in the frozen production script)."""
    from .utils import z_at_time as _z_at_time_planck18
    if cosmology is None:
        t = np.linspace(_time_at_z_planck18(np.array([z_start]))[0], _time_at_z_planck18(np.array([z_end]))[0], n_steps)
        return _z_at_time_planck18(t)
    t = np.linspace(cosmology.time_at_z(z_start), cosmology.time_at_z(z_end), n_steps)
    z = cosmology.z_at_time(t)
    z[0], z[-1] = z_start, z_end          # remove round-off at the end points
    return z


def interpolate_tree_onto_grid_v2(tree_mass_msun, tree_redshift, target_redshift, cosmology=None):
    """As ``paper_reservoir.interpolate_tree_onto_grid`` (linear in cosmic time) but in the chosen cosmology."""
    tree_mass_msun = np.atleast_2d(tree_mass_msun)
    tfun = _time_at_z_planck18 if cosmology is None else cosmology.time_at_z
    t_tree, t_target = tfun(np.asarray(tree_redshift, dtype=float)), tfun(np.asarray(target_redshift, dtype=float))
    return np.array([np.interp(t_target, t_tree, row) for row in tree_mass_msun])


def momentum_agn_wind_rate_cosmo(bh_growth_rate, halo_mass, redshift, epsilon, cosmology, f_mom=1.0):
    """Same momentum-driven wind as ``reservoir_stock.momentum_agn_wind_rate`` with H(z) from ``cosmology``:
    sigma = [(5 sqrt(2) / 2) G H(z) M_halo]^(1/3), mass loading f_mom [eps / (1 - eps)] c / sigma."""
    halo_mass = np.asarray(halo_mass, dtype=float)
    resolved = halo_mass > 0
    M_g = np.where(resolved, halo_mass, 1.0) * Msun_g
    sigma = (2.5 * np.sqrt(2) * G * cosmology.H_per_s(redshift) * M_g) ** (1.0 / 3.0)
    sigma = np.where(resolved, sigma, 0.0)
    valid = sigma > 0
    load = f_mom * epsilon / (1.0 - epsilon) * c / np.where(valid, sigma, 1.0)
    return np.where(valid, load * np.asarray(bh_growth_rate, dtype=float), 0.0)


# ---------------------------------------------------------------------------------------------------------------
# The integration (copy of reservoir_stock.run_reservoir_stock with the three switches)
# ---------------------------------------------------------------------------------------------------------------
def torque_supply_rate(M_gas, M_star, M_bh, R0_pc, eps_T=0.5, f_d=1.0, eps_rad=0.1):
    """Gravitational-torque BH supply in Msun/Gyr (Hopkins & Quataert 2011, in the form of Angles-Alcazar+2013, 2015, 2017):
        (1 - eps_rad) eps_T f_d^(5/2) (M_BH/1e8)^(1/6) (M_d/1e9) (R0/100 pc)^(-3/2) / (1 + f_0/f_gas)   Msun/yr, times 1e9,
    with M_d = f_d (M_gas + M_star), f_gas = M_gas/M_d and f_0 = 0.31 f_d^2 (M_d/1e9)^(-1/3). Zero where M_gas, M_d or M_BH is zero."""
    M_gas, M_star, M_bh = (np.asarray(x, dtype=float) for x in (M_gas, M_star, M_bh))
    M_d = f_d * (M_gas + M_star)
    ok = (M_d > 0) & (M_gas > 0) & (M_bh > 0)
    Md9 = np.where(ok, M_d, 1.0) / 1e9
    f_gas = np.where(ok, M_gas, 1.0) / np.where(ok, M_d, 1.0)
    f_0 = 0.31 * f_d ** 2 * Md9 ** (-1.0 / 3.0)
    rate_yr = eps_T * f_d ** 2.5 * (np.where(ok, M_bh, 1.0) / 1e8) ** (1.0 / 6.0) * Md9 * (R0_pc / 100.0) ** (-1.5) / (1.0 + f_0 / f_gas)
    return np.where(ok, (1.0 - eps_rad) * rate_yr * 1e9, 0.0)


def run_reservoir_v2(
    halo_mass, redshift, seed_mass, f_b=F_B_FIDUCIAL,
    epsilon_sf=PAPER_PARAMS.epsilon_sf, epsilon=None, eta_acc=PAPER_PARAMS.eta_acc,
    R_nuc_pc=PAPER_PARAMS.R_nuc_pc, n_rd=PAPER_PARAMS.n_rd, c_nfw=PAPER_PARAMS.c_nfw,
    sigma_lnj=PAPER_PARAMS.sigma_lnj, lam_median=LAMBDA_MEDIAN_FIDUCIAL,
    M_hot=M_HOT_FIDUCIAL, phi_coldhot=PHI_COLDHOT_FIDUCIAL,
    f_mom=PAPER_PARAMS.f_mom, eta_sn_scale=PAPER_PARAMS.eta_sn_scale,
    halo_growth_rate=None,
    dm_nuclear=True, inflow="conservative", cosmology="paper", n_sub=1,
    cooling_T_vir_K=None, cooling_mass=None, reionised_below_z=None, cooling_T_vir_reionised_K=1.0e4, mu_cooling=1.22,
    hot_halo="step", hot_halo_options=None, f_deliv=0.0, eddington_factor=1.0, seed_redshift=None,
    agn_wind="momentum", eps_w=0.05,
    feeding="eta", eps_T=0.5, torque_f_d=1.0, torque_unretained="ignore", torque_retention=0.05,
):
    """
    Integrate the revised MVM along a halo trajectory. Arguments and returned dictionary are those of
    ``reservoir_stock.run_reservoir_stock``, with:

    dm_nuclear : bool. Add the NFW dark matter inside R_nuc to M_enc(R_nuc) (threshold and nuclear free-fall time).
    inflow : "conservative" (halo mass gained on the grid; ``halo_growth_rate`` is ignored) or "rate" (frozen scheme,
        ``halo_growth_rate`` in Msun/Gyr required).
    cosmology : "paper" (a default ``PaperCosmology``), a ``PaperCosmology`` instance, or None (frozen Planck18 tables).
        ``redshift`` must already be the grid appropriate to this choice (``uniform_time_grid``).
    n_sub : int. 1 (default) is the frozen explicit step. n_sub > 1 splits the consumption and feedback part of each step
        into n_sub sub-steps (see the comment in the loop); inflow and the nuclear transfer remain once per step.

    hot_halo : "step" (default; the redshift-independent step at M_hot, frozen behaviour) or "correa18" (suppression factor
        f_cold + f_hot r_cool / R200 of Correa et al. 2018, see ``hot_halo_correa18``; M_hot and phi_coldhot are then unused).
        hot_halo_options is an optional dict of keyword arguments for ``hot_halo_correa18.zeta_correa18`` (Z_hot, slope,
        cooling_function, dx0_dz, the redshift shift of the hot fraction; see ``f_acc_hot``). The halo growth rate in the heating term is the mass gained in the step divided by its duration.

    f_deliv : float in [0, 1]. Fraction of the gas that passes the galaxy cut which is delivered to the nucleus on arrival,
        whatever its angular momentum (a stand-in for torques, mergers, bars or compaction removing angular momentum). The
        remaining 1 - f_deliv follows the lognormal-tail rule exactly as before. The default 0 is the original transfer, so
        existing results are unchanged; 1 delivers all galaxy gas at once and is the unrestricted limit. The delivered gas
        then competes for nuclear star formation, black hole accretion and winds in the ordinary way.

    agn_wind : "momentum" (default, King 2003: mass loading f_mom [eps/(1-eps)] c / sigma) or "energy" (energy-conserving bubble:
        Mdot_out sigma^2 / 2 = eps_w L, with L = [eps/(1-eps)] Mdot_BH c^2 and outflow speed sigma, so the mass loading is
        2 eps_w [eps/(1-eps)] (c / sigma)^2, larger than the momentum loading by 2 eps_w c / (f_mom sigma), about 300 for eps_w = 0.05
        and sigma = 100 km/s). Setting f_mom = 0 with "momentum" switches the AGN wind off, the weakest-regulation limit.
    feeding : "eta" (default; BH supply eta_acc G_nuc / t_ff) or "torque" (gravitational-torque inflow of Hopkins & Quataert 2011 in the form of
        Angles-Alcazar+2013, 2015, 2017, evaluated within R_0 = R_nuc):
            Mdot_torque = eps_T f_d^(5/2) (M_BH / 1e8)^(1/6) (M_d / 1e9) (R_nuc / 100 pc)^(-3/2) / (1 + f_0 / f_gas)   Msun / yr,
            f_d = M_d / (M_gas + M_star), f_gas = M_gas / M_d, f_0 = 0.31 f_d^2 (M_d / 1e9)^(-1/3),
        with M_gas and M_star the nuclear gas and nuclear stars (the BH is excluded) and BH growth supply (1 - epsilon) Mdot_torque
        (Angles-Alcazar+2017 eq. 1), still limited by the Eddington cap and by the gas available. The kinematic bulge-disc split that
        the papers use to obtain f_d is not available in the reservoir, so f_d is the constant torque_f_d (1 is the upper limit).
    eps_T : float >= 0. Normalisation of the torque rate (alpha_T times the mass retention rate; 0.5 is the 2017 fiducial value, calibrated
        there to the local M_BH - M_bulge relation with a kpc-scale aperture, 0.05 and 5 were also run, FIRE uses 2.5).
    torque_f_d : float in (0, 1]. Constant disc fraction f_d.
    torque_unretained : what happens to the inflow that is not accreted, (1 / torque_retention - 1) times the BH growth. "ignore" (default):
        nothing, the nuclear gas loses only the BH growth, as with feeding="eta". "lose": it is removed from the nuclear gas and counted as
        outflow (limited to the nuclear gas available). "return": it moves from the nuclear to the galaxy reservoir (baryons conserved).
    torque_retention : float in (0, 1]. Mass retention rate used only for the unretained gas above (the BH rate itself is set by eps_T).
    eps_w : float in (0, 1]. Fraction of the AGN luminosity coupled to the wind in the "energy" mode (0.05 is the Di Matteo+05 value).
    eddington_factor : float > 0. Multiplies the Eddington accretion cap (kappa_edd). The default 1 is the strict Eddington limit
        of the radiative efficiency epsilon; values above 1 allow mildly super-Eddington accretion and leave the AGN wind
        loading (which depends on epsilon only) unchanged.
    seed_redshift : None (default; the seed exists from the first grid node, the original behaviour) or a redshift at which the
        seed is planted. Before it the black hole has zero mass, so there is no accretion and no AGN wind; it is planted with
        seed_mass in the first step that starts at or below that redshift. Gas is not held back, so the host builds up as usual.

    cooling_T_vir_K, cooling_mass : optional cooling gate (default None = off, which reproduces the frozen behaviour exactly).
        While the halo is below the threshold (virial temperature mu m_p V_vir^2 / 2k_B >= cooling_T_vir_K, or halo mass >=
        cooling_mass, which replaces the temperature condition) gas still arrives and is cut and transferred as usual, but it
        cannot cool: star formation at both scales and nuclear black hole accretion are switched off. The gas stays in the
        reservoirs and is used once the gate opens. This is the treatment of the cooling threshold in the Ashvini event
        integrator and in Stochastic_Occupation (gas can accumulate but cannot form stars). reionised_below_z and
        cooling_T_vir_reionised_K add, below that redshift, the further condition T_vir >= cooling_T_vir_reionised_K.
        mu_cooling is the mean molecular weight in T_vir (1.22, neutral, as in Stochastic_Occupation).

    Extra returned keys: ``cum_in`` (cumulative baryon inflow, Msun), ``halo_gain`` (sum over steps of the positive halo
    mass increments, Msun), ``halo_decrease_clipped`` (sum of the halo mass decreases that the conservative scheme does not
    deliver as negative inflow), ``budget_ratio`` = cum_in / (f_b halo_gain), at most 1 and equal to the mass-weighted
    mean suppression when the scheme is conservative.
    """
    if cosmology == "paper":
        cosmology = PaperCosmology()
    if inflow not in ("conservative", "rate"):
        raise ValueError("inflow must be 'conservative' or 'rate'")
    if hot_halo not in ("step", "correa18"):
        raise ValueError("hot_halo must be 'step' or 'correa18'")
    if not 0.0 <= f_deliv <= 1.0:
        raise ValueError("f_deliv must lie in [0, 1]")
    if not eddington_factor > 0.0:
        raise ValueError("eddington_factor must be positive")
    if agn_wind not in ("momentum", "energy"):
        raise ValueError("agn_wind must be 'momentum' or 'energy'")
    if not 0.0 < eps_w <= 1.0:
        raise ValueError("eps_w must lie in (0, 1]")
    if feeding not in ("eta", "torque"):
        raise ValueError("feeding must be 'eta' or 'torque'")
    if not eps_T >= 0.0:
        raise ValueError("eps_T must be non-negative")
    if not 0.0 < torque_f_d <= 1.0:
        raise ValueError("torque_f_d must lie in (0, 1]")
    if torque_unretained not in ("ignore", "lose", "return"):
        raise ValueError("torque_unretained must be 'ignore', 'lose' or 'return'")
    if not 0.0 < torque_retention <= 1.0:
        raise ValueError("torque_retention must lie in (0, 1]")
    n_sub = int(n_sub)
    if n_sub < 1:
        raise ValueError("n_sub must be >= 1")
    halo_mass = np.atleast_2d(np.asarray(halo_mass, dtype=float))
    N, n = halo_mass.shape
    redshift = np.asarray(redshift, dtype=float)
    cosmic_time = _time_at_z_planck18(redshift) if cosmology is None else cosmology.time_at_z(redshift)
    om = OMEGA_M_FIDUCIAL if cosmology is None else cosmology.omega_m
    ol = OMEGA_LAMBDA_FIDUCIAL if cosmology is None else cosmology.omega_lambda
    H0 = 67.8 if cosmology is None else cosmology.H0_km_s_mpc
    eps_rad = PAPER_PARAMS.epsilon if epsilon is None else epsilon
    kappa_edd = float(bh_slimdisk.eddington_rate_std_per_unit_mass(eps_rad)) * eddington_factor

    def agn_wind_mass(dbh_over_dt, hm, z_mid, dt_):
        """Gas mass the AGN wind demands in a (sub)step of length dt_ for a BH growth rate dbh_over_dt."""
        if cosmology is None:
            w = momentum_agn_wind_rate(dbh_over_dt, hm, z_mid, eps_rad, f_mom)
            sigma = np.asarray(bh_slimdisk.pznk11.velocity_dispersion(hm, z_mid), dtype=float)       # cm/s
        else:
            w = momentum_agn_wind_rate_cosmo(dbh_over_dt, hm, z_mid, eps_rad, cosmology, f_mom)
            Mg = np.where(hm > 0, hm, 1.0) * Msun_g
            sigma = np.where(hm > 0, (2.5 * np.sqrt(2) * G * cosmology.H_per_s(z_mid) * Mg) ** (1.0 / 3.0), 0.0)
        if agn_wind == "energy":
            ok = sigma > 0
            load = 2.0 * eps_w * eps_rad / (1.0 - eps_rad) * (c / np.where(ok, sigma, 1.0)) ** 2
            w = np.where(ok, load * np.asarray(dbh_over_dt, dtype=float), 0.0)
        return w * dt_

    def supply_rate(Gn, sn_nuc, bh_now, inv_nuc):
        """BH growth supply (Msun/Gyr) before the Eddington cap: eta_acc G_nuc / t_ff, or the torque rate."""
        if feeding == "eta":
            return eta_acc * Gn * inv_nuc
        return torque_supply_rate(Gn, sn_nuc, bh_now, R_nuc_pc, eps_T, torque_f_d, eps_rad)

    def unretained_gas(dbh_, G_left):
        """Inflow not accreted, (1/retention - 1) dbh, limited to the nuclear gas left; zero unless the option asks for it."""
        if feeding != "torque" or torque_unretained == "ignore":
            return np.zeros_like(dbh_)
        return np.minimum(dbh_ * (1.0 / torque_retention - 1.0), G_left)

    if inflow == "rate":
        if halo_growth_rate is None:
            raise ValueError("inflow='rate' needs halo_growth_rate (Msun/Gyr), e.g. from paper_reservoir.grumpy_halo_growth_rate")
        halo_growth_rate = np.atleast_2d(np.asarray(halo_growth_rate, dtype=float))
    seed_mass = np.broadcast_to(np.asarray(seed_mass, dtype=float), (N,))

    def zeros():
        return np.zeros((N, n))

    bh, gas_gal, gas_nuc, gas_un = zeros(), zeros(), zeros(), zeros()
    stars_gal, stars_nuc = zeros(), zeros()
    mdot_in, mdot_out, mdot_out_sn, A_hist = zeros(), zeros(), zeros(), zeros()
    sfr_gal, sfr_nuc, tff_gal_h, tff_nuc_h = zeros(), zeros(), zeros(), zeros()
    wind_demand, w_agn, w_sn = zeros(), zeros(), zeros()
    transfer_nuc = zeros()
    lim_nuc = np.zeros((N, n), dtype=bool)
    lim_gal = np.zeros((N, n), dtype=bool)
    wcap = np.zeros((N, n), dtype=bool)
    bh[:, 0] = seed_mass if (seed_redshift is None or redshift[0] <= seed_redshift) else 0.0

    m = zeros()
    ln_jmed = zeros()
    F_up = zeros()
    F_cur = zeros()
    cut = np.full((N, n), -np.inf)
    cum_in = np.zeros(N)
    cum_out = np.zeros(N)
    halo_gain = np.zeros(N)
    halo_clip = np.zeros(N)
    R_nuc_cm = R_nuc_pc * pc_cm
    use_gate = (cooling_T_vir_K is not None) or (cooling_mass is not None) or (reionised_below_z is not None)

    def cooling_gate(hm_, z_):
        """1.0 where gas can cool (star formation and nuclear accretion allowed), 0.0 where it cannot."""
        _, V_cms = virial_radius_velocity(np.where(hm_ > 0, hm_, 1.0), z_, om, ol, H0)
        T_vir = mu_cooling * 1.6726219e-24 * V_cms ** 2 / (2.0 * 1.380649e-16)
        if cooling_mass is not None:
            ok = hm_ >= cooling_mass
        elif cooling_T_vir_K is not None:
            ok = T_vir >= cooling_T_vir_K
        else:
            ok = np.ones_like(hm_, dtype=bool)
        if reionised_below_z is not None and z_ < reionised_below_z:
            ok = ok & (T_vir >= cooling_T_vir_reionised_K)
        return np.where(ok & (hm_ > 0), 1.0, 0.0)

    for j in range(1, n):
        dt = cosmic_time[j] - cosmic_time[j - 1]
        z_mid = 0.5 * (redshift[j - 1] + redshift[j])
        k = j - 1
        hm = halo_mass[:, k]
        has_halo = hm > 0
        gate = cooling_gate(hm, z_mid) if use_gate else None
        gn0, gg0 = gas_nuc[:, k], gas_gal[:, k]
        sn0, sg0, bh0 = stars_nuc[:, k], stars_gal[:, k], bh[:, k]
        if seed_redshift is not None:
            if redshift[k] > seed_redshift:
                bh0 = np.zeros(N)                     # not yet planted: no black hole, so no accretion and no AGN wind
            elif k > 0 and redshift[k - 1] > seed_redshift:
                bh0 = seed_mass.copy()                # planted at the start of this step

        # --- 1. inflow, galaxy cut (memoryless), nuclear transfer (with history) ---
        if inflow == "rate":
            rate_k = halo_growth_rate[:, k]
        else:
            dM = halo_mass[:, j] - hm                      # mass the halo gains in this step on the integration grid
            halo_gain += np.maximum(dM, 0.0)
            halo_clip += np.maximum(-dM, 0.0)
            rate_k = np.maximum(dM, 0.0) / dt              # Msun/Gyr; times dt below this is exactly the mass gained
        if hot_halo == "step":
            zeta_ch = cold_hot_mode_suppression(hm, M_hot=M_hot, phi=phi_coldhot)
        else:
            R_h_cm, V_h_cms = virial_radius_velocity(np.where(has_halo, hm, 1.0), z_mid, om, ol, H0)
            zeta_ch = zeta_correa18(hm, rate_k, R_h_cm, V_h_cms, z=z_mid, **(hot_halo_options or {}))
        A_in = uv_suppression_mass_only(np.full(N, z_mid), hm) * zeta_ch * f_b * rate_k
        mdot_in[:, j] = A_in
        fresh = A_in * dt
        cum_in += fresh
        R_vir_cm, _ = virial_radius_velocity(np.where(has_halo, hm, 1.0), z_mid, om, ol, H0)
        R_gal_cm = n_rd * lam_median * R_vir_cm / np.sqrt(2.0)
        M_dm_gal = nfw_dark_matter_mass(hm, R_gal_cm / R_vir_cm, c_nfw, f_b)
        M_dm_nuc = nfw_dark_matter_mass(hm, R_nuc_cm / R_vir_cm, c_nfw, f_b) if dm_nuclear else 0.0
        jmed = median_specific_angular_momentum(hm, z_mid, lam_median)
        ln_jmed[:, k] = np.log(np.where(jmed > 0, jmed, 1.0))
        a_gal = np.where(has_halo, ln_jthresh(M_dm_gal + bh0 + gn0 + gg0 + sn0 + sg0, R_gal_cm), -np.inf)
        f_gal = np.where(has_halo, ndtr((a_gal - ln_jmed[:, k]) / sigma_lnj), 0.0)
        m[:, k] = fresh * f_gal
        # Prompt delivery: a fraction f_deliv of this cohort goes straight to the nucleus. What is left of the cohort keeps the
        # same j distribution (it is a proportional share), so the tail rule below applies to it unchanged.
        direct = f_deliv * m[:, k]
        m[:, k] -= direct
        F_up[:, k] = f_gal
        gas_un[:, j] = gas_un[:, k] + fresh * (1.0 - f_gal)
        ln_jt_nuc = np.where(has_halo, ln_jthresh(M_dm_nuc + bh0 + gn0 + sn0, R_nuc_cm), -np.inf)
        T = nuclear_transfer(m, ln_jmed, F_up, F_cur, cut, ln_jt_nuc, sigma_lnj, k + 1) + direct
        transfer_nuc[:, j] = T
        G_gal1 = m[:, :k + 1].sum(axis=1)
        G_nuc1 = gn0 + T

        if n_sub == 1:
            # --- 2. demands from the post-transfer state ---
            tff_nuc = bh_slimdisk.time_freefall_enclosed(M_dm_nuc + bh0 + G_nuc1 + sn0, R_nuc_pc=R_nuc_pc)
            tff_gal = bh_slimdisk.time_freefall_enclosed(M_dm_gal + bh0 + G_gal1 + G_nuc1 + sn0 + sg0, R_nuc_pc=R_gal_cm / pc_cm)
            tff_nuc_h[:, j], tff_gal_h[:, j] = tff_nuc, tff_gal
            with np.errstate(divide="ignore", invalid="ignore"):
                inv_nuc = np.where(np.isfinite(tff_nuc) & (tff_nuc > 0), 1.0 / tff_nuc, 0.0)
            A_bh = supply_rate(G_nuc1, sn0, bh0, inv_nuc)
            if gate is not None:
                A_bh = A_bh * gate
            A_hist[:, j] = A_bh
            dbh_full = strict_eddington_step(bh0, A_bh, kappa_edd, dt) - bh0
            sf_n_full = star_formation_demand(G_nuc1, tff_nuc, epsilon_sf, dt)
            sf_g_full = star_formation_demand(G_gal1, tff_gal, epsilon_sf, dt)
            if gate is not None:
                sf_n_full, sf_g_full = sf_n_full * gate, sf_g_full * gate

            # --- 3. primary consumption, proportional sharing if a reservoir cannot meet its demands ---
            dem_n = dbh_full + sf_n_full
            phi_n = np.where(dem_n > G_nuc1, G_nuc1 / np.where(dem_n > 0, dem_n, 1.0), 1.0)
            phi_g = np.where(sf_g_full > G_gal1, G_gal1 / np.where(sf_g_full > 0, sf_g_full, 1.0), 1.0)
            lim_nuc[:, j], lim_gal[:, j] = phi_n < 1.0, phi_g < 1.0
            dbh, sf_n, sf_g = dbh_full * phi_n, sf_n_full * phi_n, sf_g_full * phi_g
            bh[:, j] = bh0 + dbh
            stars_nuc[:, j] = sn0 + sf_n
            stars_gal[:, j] = sg0 + sf_g
            sfr_nuc[:, j], sfr_gal[:, j] = sf_n / dt, sf_g / dt
            G_nuc2 = _settle(G_nuc1 - dbh - sf_n, G_nuc1, "nuclear gas")
            G_gal2 = _settle(G_gal1 - sf_g, G_gal1, "galaxy gas")
            m[:, :k + 1] *= np.where(G_gal1 > 0, G_gal2 / np.where(G_gal1 > 0, G_gal1, 1.0), 1.0)[:, None]
            extra = unretained_gas(dbh, G_nuc2)
            G_nuc2 = G_nuc2 - extra
            if torque_unretained == "return":
                G_gal2 = G_gal2 + extra
                extra_lost = np.zeros(N)
            else:
                extra_lost = extra

            # --- 4. feedback driven by what was achieved, removed in proportion to gas mass, capped at the gas ---
            W_agn = agn_wind_mass(dbh / dt, hm, z_mid, dt)
            W_sn = eta_sn_scale * sn.mass_loading_factor(z_mid, hm, 0.0) * (sf_n + sf_g)
            W = W_agn + W_sn
            pool = G_gal2 + G_nuc2
            take = np.minimum(W, pool)
            keep = np.where(pool > 0, 1.0 - take / np.where(pool > 0, pool, 1.0), 1.0)
            m[:, :k + 1] *= keep[:, None]
            share = np.where(W > 0, take / np.where(W > 0, W, 1.0), 0.0)
            wcap[:, j] = W > pool
            wind_demand[:, j], w_agn[:, j], w_sn[:, j] = W, W_agn * share, W_sn * share
            cum_out += take + extra_lost
            mdot_out[:, j] = (take + extra_lost) / dt
            mdot_out_sn[:, j] = W_sn * share / dt

            # --- 5. advance ---
            gas_nuc[:, j] = G_nuc2 * keep
            gas_gal[:, j] = G_gal2 * keep
            if torque_unretained == "return":      # returned gas joins the newest cohort if the cohorts cannot hold it
                m[:, k] += np.maximum(gas_gal[:, j] - m[:, :k + 1].sum(axis=1), 0.0)
        else:
            # --- steps 2-5 with n_sub sub-steps ---------------------------------------------------------------
            # The explicit consumption and the capped, proportional feedback removal are first-order accurate; where the
            # feedback depletes a reservoir within one step (the "wind_cap" steps) the result depends on the step. Here the
            # step is split into n_sub equal sub-steps, with the free-fall times, the Eddington step, star formation and both
            # outflows recomputed from the updated state in each. Inflow and the nuclear transfer are done once per step
            # (above). All gas cohorts of a halo are scaled by the same factor, so they are rescaled once at the end.
            dts = dt / n_sub
            Gg, Gn, bh_c, sn_c, sg_c = G_gal1.copy(), G_nuc1.copy(), bh0.copy(), sn0.copy(), sg0.copy()
            dbh_t, sfn_t, sfg_t = np.zeros(N), np.zeros(N), np.zeros(N)
            Wd_t, Wa_t, Ws_t, take_t, lost_t = np.zeros(N), np.zeros(N), np.zeros(N), np.zeros(N), np.zeros(N)
            A_t, tn_first, tg_first = np.zeros(N), None, None
            any_ln, any_lg, any_wc = np.zeros(N, dtype=bool), np.zeros(N, dtype=bool), np.zeros(N, dtype=bool)
            for _s in range(n_sub):
                tff_nuc = bh_slimdisk.time_freefall_enclosed(M_dm_nuc + bh_c + Gn + sn_c, R_nuc_pc=R_nuc_pc)
                tff_gal = bh_slimdisk.time_freefall_enclosed(M_dm_gal + bh_c + Gg + Gn + sn_c + sg_c, R_nuc_pc=R_gal_cm / pc_cm)
                if tn_first is None:
                    tn_first, tg_first = tff_nuc, tff_gal
                with np.errstate(divide="ignore", invalid="ignore"):
                    inv_nuc = np.where(np.isfinite(tff_nuc) & (tff_nuc > 0), 1.0 / tff_nuc, 0.0)
                A_bh = supply_rate(Gn, sn_c, bh_c, inv_nuc)
                if gate is not None:
                    A_bh = A_bh * gate
                A_t += A_bh / n_sub
                dbh_full = strict_eddington_step(bh_c, A_bh, kappa_edd, dts) - bh_c
                sf_n_full = star_formation_demand(Gn, tff_nuc, epsilon_sf, dts)
                sf_g_full = star_formation_demand(Gg, tff_gal, epsilon_sf, dts)
                if gate is not None:
                    sf_n_full, sf_g_full = sf_n_full * gate, sf_g_full * gate
                dem_n = dbh_full + sf_n_full
                phi_n = np.where(dem_n > Gn, Gn / np.where(dem_n > 0, dem_n, 1.0), 1.0)
                phi_g = np.where(sf_g_full > Gg, Gg / np.where(sf_g_full > 0, sf_g_full, 1.0), 1.0)
                any_ln |= phi_n < 1.0
                any_lg |= phi_g < 1.0
                dbh, sf_n, sf_g = dbh_full * phi_n, sf_n_full * phi_n, sf_g_full * phi_g
                bh_c, sn_c, sg_c = bh_c + dbh, sn_c + sf_n, sg_c + sf_g
                Gn2 = _settle(Gn - dbh - sf_n, Gn, "nuclear gas")
                Gg2 = _settle(Gg - sf_g, Gg, "galaxy gas")
                extra = unretained_gas(dbh, Gn2)
                Gn2 = Gn2 - extra
                if torque_unretained == "return":
                    Gg2 = Gg2 + extra
                else:
                    lost_t += extra
                W_agn = agn_wind_mass(dbh / dts, hm, z_mid, dts)
                W_sn = eta_sn_scale * sn.mass_loading_factor(z_mid, hm, 0.0) * (sf_n + sf_g)
                W = W_agn + W_sn
                pool = Gg2 + Gn2
                take = np.minimum(W, pool)
                keep = np.where(pool > 0, 1.0 - take / np.where(pool > 0, pool, 1.0), 1.0)
                share = np.where(W > 0, take / np.where(W > 0, W, 1.0), 0.0)
                any_wc |= W > pool
                dbh_t += dbh; sfn_t += sf_n; sfg_t += sf_g
                Wd_t += W; Wa_t += W_agn * share; Ws_t += W_sn * share; take_t += take
                Gn, Gg = Gn2 * keep, Gg2 * keep
            tff_nuc_h[:, j], tff_gal_h[:, j] = tn_first, tg_first
            A_hist[:, j] = A_t
            lim_nuc[:, j], lim_gal[:, j], wcap[:, j] = any_ln, any_lg, any_wc
            bh[:, j] = bh_c
            stars_nuc[:, j], stars_gal[:, j] = sn_c, sg_c
            sfr_nuc[:, j], sfr_gal[:, j] = sfn_t / dt, sfg_t / dt
            m[:, :k + 1] *= np.where(G_gal1 > 0, Gg / np.where(G_gal1 > 0, G_gal1, 1.0), 1.0)[:, None]
            wind_demand[:, j], w_agn[:, j], w_sn[:, j] = Wd_t, Wa_t, Ws_t
            cum_out += take_t + lost_t
            mdot_out[:, j] = (take_t + lost_t) / dt
            mdot_out_sn[:, j] = Ws_t / dt
            gas_nuc[:, j] = Gn
            gas_gal[:, j] = Gg
            if torque_unretained == "return":      # returned gas joins the newest cohort if the cohorts cannot hold it
                m[:, k] += np.maximum(Gg - m[:, :k + 1].sum(axis=1), 0.0)

    baryon_now = gas_gal[:, -1] + gas_nuc[:, -1] + gas_un[:, -1] + stars_gal[:, -1] + stars_nuc[:, -1] \
        + (bh[:, -1] - seed_mass) + cum_out
    residual = (baryon_now - cum_in) / np.maximum(cum_in, 1.0)

    resolved = halo_mass > 0
    first = np.argmax(resolved, axis=1)
    formed = resolved.any(axis=1)
    host_baryons = f_b * halo_mass
    with np.errstate(divide="ignore", invalid="ignore"):
        bh_to_host = np.where(resolved, bh / host_baryons, np.nan)
        seed_at_formation = np.where(formed, bh[:, 0] / host_baryons[np.arange(N), first], np.nan)
        budget_ratio = np.where(halo_gain > 0, cum_in / (f_b * halo_gain), np.nan)
    z_first = np.where(formed, redshift[first], np.nan)

    return dict(
        transfer_nuc=transfer_nuc, bh_to_host_baryons=bh_to_host, seed_over_host_baryons_at_formation=seed_at_formation, z_first_resolved=z_first,
        bh_mass=bh, gas_gal=gas_gal, gas_nuc=gas_nuc, gas_unavailable=gas_un, stars_gal=stars_gal, stars_nuc=stars_nuc,
        gas_mass=gas_gal + gas_nuc, stars_mass=stars_gal + stars_nuc,
        halo_mass=halo_mass, cosmic_time=cosmic_time, redshift=redshift,
        mdot_in=mdot_in, mdot_out=mdot_out, mdot_out_sn=mdot_out_sn, A_bh=A_hist,
        sfr_gal=sfr_gal, sfr_nuc=sfr_nuc, t_ff_gal=tff_gal_h, t_ff_nuc=tff_nuc_h, kappa_edd=kappa_edd,
        limiter_nuc=lim_nuc, limiter_gal=lim_gal, wind_cap=wcap, wind_demand=wind_demand,
        wind_taken_agn=w_agn, wind_taken_sn=w_sn, baryon_residual=residual,
        cum_in=cum_in, halo_gain=halo_gain, halo_decrease_clipped=halo_clip, budget_ratio=budget_ratio,
    )


# ---------------------------------------------------------------------------------------------------------------
# Critical seed and the single-crossing check
# ---------------------------------------------------------------------------------------------------------------
def critical_seed_v2(halo_mass, redshift, f_bh=PAPER_PARAMS.f_bh, seed_mass_lo=1e-2, seed_mass_hi=None,
                     n_iter=40, return_F=False, **run_kwargs):
    """
    M_seed,crit by bisection in ln M_seed on F = M_BH / (f_BH M_star,tot) - 1 at the last grid point; identical logic and
    bracket to ``reservoir_stock.critical_seed_stock``. Returns (M_seed_crit, never_reaches_target, already_above_at_lo)
    (plus F at the solution if return_F). Assumes F crosses zero once: use ``single_crossing_report`` to test that.
    """
    halo_mass = np.atleast_2d(halo_mass)
    N = halo_mass.shape[0]
    lo = np.full(N, float(seed_mass_lo))
    hi = (2.0 * f_bh * F_B_FIDUCIAL * halo_mass[:, -1]) if seed_mass_hi is None else np.full(N, float(seed_mass_hi))

    def F(seed):
        return target_residual(run_reservoir_v2(halo_mass, redshift, seed, **run_kwargs), f_bh)

    above, never = F(lo) > 0.0, F(hi) < 0.0
    for _ in range(n_iter):
        mid = np.sqrt(lo * hi)
        neg = F(mid) < 0.0
        lo = np.where(neg, mid, lo)
        hi = np.where(neg, hi, mid)
    M = np.where(above | never, np.nan, np.sqrt(lo * hi))
    if return_F:
        return M, never, above, F(np.where(np.isnan(M), lo, M))
    return M, never, above


def single_crossing_report(halo_mass, redshift, f_bh=PAPER_PARAMS.f_bh, n_grid=33, seed_mass_lo=1e-2, **run_kwargs):
    """
    Test, for every tree, that F(M_seed) crosses zero exactly once, on a log-spaced seed grid between the bisection bracket
    limits. Returns per-tree arrays: n_sign_changes (the quantity that matters for the bisection), max_decrease (largest fall
    of F between adjacent grid seeds; informational: F can fall at seeds far above the root, where the black hole's own
    feedback removes gas, without affecting the root), the seeds and F. A grid cannot exclude a crossing pair narrower than
    its spacing, so use n_grid >= 33 (about 0.9 dex per interval over 1e-2 to 1e12 Msun) and treat the result as a check,
    not a proof.
    """
    halo_mass = np.atleast_2d(halo_mass)
    N = halo_mass.shape[0]
    hi = 2.0 * f_bh * F_B_FIDUCIAL * halo_mass[:, -1]
    frac = np.linspace(0.0, 1.0, n_grid)
    seeds = np.exp(np.log(seed_mass_lo) + frac[None, :] * (np.log(hi) - np.log(seed_mass_lo))[:, None])
    Fm = np.empty((N, n_grid))
    for i in range(n_grid):
        Fm[:, i] = target_residual(run_reservoir_v2(halo_mass, redshift, seeds[:, i], **run_kwargs), f_bh)
    sign = np.sign(Fm)
    n_changes = (sign[:, 1:] != sign[:, :-1]).sum(axis=1)
    max_decrease = np.maximum(0.0, (Fm[:, :-1] - Fm[:, 1:])).max(axis=1)
    return dict(n_sign_changes=n_changes, max_decrease=max_decrease, seeds=seeds, F=Fm)
