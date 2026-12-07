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

Structure (December 2026). The integration loop that used to be in this file is now ``ashvini.reservoir`` (settings in
``config.py``, the stages of a step in ``stages.py``, the loop in ``model.py``) calling the physics in ``ashvini.processes``.
This module keeps the public names and the flat keyword interface of ``run_reservoir_v2`` so that existing scripts and run
specifications work unchanged; for new code use ``ashvini.reservoir.run`` with a ``ReservoirConfig``. The original loop is kept
in ``ashvini/legacy/reservoir_stock_v2_loop.py`` as the reference for tests/test_reservoir_refactor.py.
"""

import numpy as np

from .paper_reservoir import F_B_FIDUCIAL, M_HOT_FIDUCIAL, PHI_COLDHOT_FIDUCIAL, LAMBDA_MEDIAN_FIDUCIAL
from .paper_reservoir_params import PAPER_PARAMS
from .constants import Gyr_s, Msun_g, pc_cm
from .processes import black_holes as _bh, feedback as _fb
from .processes.black_holes import strict_eddington_step                            # noqa: F401  (any consistent units)
from .reservoir import ReservoirConfig, run
from .reservoir import critical_seed as _critical_seed, single_crossing_report as _single_crossing_report
from .reservoir.cosmology import PaperCosmology, uniform_time_grid                  # noqa: F401
from .reservoir.cosmology import interpolate_tree_onto_grid as interpolate_tree_onto_grid_v2   # noqa: F401
from .reservoir.critical_seed import target_residual                                # noqa: F401

LEGACY = dict(dm_nuclear=False, inflow="rate", cosmology=None)


# The model itself works in CGS. These two keep the Msun, Msun/Gyr and pc interface this module has always had.
def torque_supply_rate(M_gas, M_star, M_bh, R0_pc, eps_T=0.5, f_d=1.0, eps_rad=0.1):
    """Torque-driven black hole supply in Msun/Gyr, for masses in Msun and R0 in pc (see processes.black_holes)."""
    m = lambda x: np.asarray(x, dtype=float) * Msun_g
    return _bh.torque_supply_rate(m(M_gas), m(M_star), m(M_bh), R0_pc * pc_cm, eps_T, f_d, eps_rad) * (Gyr_s / Msun_g)


def momentum_agn_wind_rate_cosmo(bh_growth_rate, halo_mass, redshift, epsilon, cosmology, f_mom=1.0):
    """Momentum-driven AGN wind in Msun/Gyr, for a growth rate in Msun/Gyr and a halo mass in Msun (see processes.feedback)."""
    rate_g_s = np.asarray(bh_growth_rate, dtype=float) * (Msun_g / Gyr_s)
    w = _fb.momentum_agn_wind_rate_cosmo(rate_g_s, np.asarray(halo_mass, dtype=float) * Msun_g, redshift, epsilon, cosmology, f_mom)
    return w * (Gyr_s / Msun_g)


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

    cooling_T_vir_K, cooling_mass : optional cooling threshold (default None = off, which reproduces the frozen behaviour exactly).
        While the halo is below the threshold (virial temperature mu m_p V_vir^2 / 2k_B >= cooling_T_vir_K, or halo mass >=
        cooling_mass, which replaces the temperature condition) gas still arrives and is cut and transferred as usual, but it
        cannot cool: star formation at both scales and nuclear black hole accretion are switched off. The gas stays in the
        reservoirs and is used once the halo can cool. This is the treatment of the cooling threshold in the Ashvini event
        integrator and in Stochastic_Occupation (gas can accumulate but cannot form stars). reionised_below_z and
        cooling_T_vir_reionised_K add, below that redshift, the further condition T_vir >= cooling_T_vir_reionised_K.
        mu_cooling is the mean molecular weight in T_vir (1.22, neutral, as in Stochastic_Occupation).

    Extra returned keys: ``cum_in`` (cumulative baryon inflow, Msun), ``halo_gain`` (sum over steps of the positive halo
    mass increments, Msun), ``halo_decrease_clipped`` (sum of the halo mass decreases that the conservative scheme does not
    deliver as negative inflow), ``budget_ratio`` = cum_in / (f_b halo_gain), at most 1 and equal to the mass-weighted
    mean suppression when the scheme is conservative.
    """
    cfg = ReservoirConfig.from_kwargs(
        f_b=f_b, epsilon_sf=epsilon_sf, epsilon=epsilon, eta_acc=eta_acc, R_nuc_pc=R_nuc_pc, n_rd=n_rd, c_nfw=c_nfw,
        sigma_lnj=sigma_lnj, lam_median=lam_median, M_hot=M_hot, phi_coldhot=phi_coldhot, f_mom=f_mom,
        eta_sn_scale=eta_sn_scale, dm_nuclear=dm_nuclear, inflow=inflow, cosmology=cosmology, n_sub=n_sub,
        cooling_T_vir_K=cooling_T_vir_K, cooling_mass=cooling_mass, reionised_below_z=reionised_below_z,
        cooling_T_vir_reionised_K=cooling_T_vir_reionised_K, mu_cooling=mu_cooling, hot_halo=hot_halo,
        hot_halo_options=hot_halo_options, f_deliv=f_deliv, eddington_factor=eddington_factor, seed_redshift=seed_redshift,
        agn_wind=agn_wind, eps_w=eps_w, feeding=feeding, eps_T=eps_T, torque_f_d=torque_f_d,
        torque_unretained=torque_unretained, torque_retention=torque_retention)
    return run(halo_mass, redshift, seed_mass, cfg, halo_growth_rate)


def critical_seed_v2(halo_mass, redshift, f_bh=PAPER_PARAMS.f_bh, seed_mass_lo=1e-2, seed_mass_hi=None,
                     n_iter=40, return_F=False, **run_kwargs):
    """
    M_seed,crit by bisection in ln M_seed on F = M_BH / (f_BH M_star,tot) - 1 at the last grid point; identical logic and
    bracket to ``reservoir_stock.critical_seed_stock``. Returns (M_seed_crit, never_reaches_target, already_above_at_lo)
    (plus F at the solution if return_F). Assumes F crosses zero once: use ``single_crossing_report`` to test that.
    ``run_kwargs`` are the keyword arguments of ``run_reservoir_v2``.
    """
    growth_rate = run_kwargs.pop("halo_growth_rate", None)
    cfg = ReservoirConfig.from_kwargs(**run_kwargs)
    return _critical_seed(halo_mass, redshift, cfg, f_bh, seed_mass_lo, seed_mass_hi, n_iter, return_F, growth_rate)


def single_crossing_report(halo_mass, redshift, f_bh=PAPER_PARAMS.f_bh, n_grid=33, seed_mass_lo=1e-2, **run_kwargs):
    """Test that F(M_seed) crosses zero once per tree on a log-spaced seed grid; see ``ashvini.reservoir.single_crossing_report``."""
    growth_rate = run_kwargs.pop("halo_growth_rate", None)
    cfg = ReservoirConfig.from_kwargs(**run_kwargs)
    return _single_crossing_report(halo_mass, redshift, cfg, f_bh, n_grid, seed_mass_lo, growth_rate)
