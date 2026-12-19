"""
Dedicated reservoir integrator for the 2026 "Differential Growth" paper's
own bespoke halo-baryon-accretion + gas/star ODEs (the paper's Eqs.
halo_accretion, inflow, gas, stars) -- NOT the same computation as
main.run_forest(), which implements Ashvini's own separate,
general-purpose gas_inflow_rate/star_formation_rate, calibrated for a
different set of production runs (the Menon & Power 2024 reproduction,
SFR/dust/metals modelling, etc.) that this paper's model was never
validated against and was not intended to share.

Only the pieces that WERE actually ported into Ashvini and validated
against this paper are reused here: black_holes_growth_slimdisk's
closed-form BH growth + graded super-Eddington cap, spin's Novikov-Thorne
epsilon(a*), and the King (2003) AGN wind term. The halo-accretion/
gas-inflow/star-formation equations below are new, implementing the
paper's own equations directly -- see docs/2026_paper_session_code_catalogue.md
for why the original standalone prototype that first implemented them
(ashvini_halo_model.py) no longer exists anywhere to import instead.

Section 2 of the paper (2026-09 revision) settles the two pieces that were
previously undefined:

    zeta(M_halo, z) = zeta_UV(M_halo, z) * zeta_ch(M_halo): the product of
        a UV-suppression window (uv_suppression_mass_only below, the
        literature-standard Okamoto et al. 2008 mass/z-only step function
        -- NOT reionization.uv_suppression's own full form, whose extra
        ratio_term correction needs a genuinely differentiable dM_halo/dt
        that a real merger tree's raw mass history does not have at a
        resolved merger; ablation-tested directly to change M_seed,crit
        by at most +0.04 dex across this paper's full halo-mass grid, so
        dropped in favour of the simpler, non-fragile literature form)
        and a cold/hot-mode transition (cold_hot_mode_suppression below,
        same step-function form reused with different arguments, per
        Kravtsov & Manwadkar 2022's implementation choice) -- see Eq.
        coldhot/stepfunc. Applied to the *full* accreted mass (smooth +
        merger, undifferentiated).

    t_star = t_ff/epsilon_sf, where t_ff is the *same* nuclear free-fall
        time (black_holes_growth_slimdisk.time_freefall_enclosed,
        M_enc = M_BH+M_gas+M_star, R_nuc=100 pc) that sets the black
        hole's own nuclear supply -- not a separate galactic-scale
        dynamical time. An earlier attempt using Ashvini's own
        time_freefall(z)=0.141*Hubble_time(z) gave M_BH ~50x M_star at the
        fiducial halo mass; a second attempt using the paper's own
        orbital-timescale approximation (t_orb ~ 8.8 Myr *
        (r/r_200/1e-3)*(1+z)^-1.5) got within an order of magnitude but
        not exactly reproducing the target -- both superseded by this
        shared-clock picture, which keeps stars and the black hole
        competing for literally the same reservoir on the same timescale,
        differing only by efficiency (epsilon_sf vs eta_acc).

Any number produced by this module that is quoted in the paper should
still be cross-checked against Ashvini's own record of the original run,
if one turns up, rather than trusted blind -- see
docs/2026_paper_session_code_catalogue.md.
"""

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import erf

from . import black_holes_growth_slimdisk as bh_slimdisk
from . import reionization as reion
from . import supernovae_feedback as sn
from .constants import G, Msun_g, pc_cm
from .processes.accretion import cold_hot_mode_suppression
from .processes.halo_growth import (grumpy_halo_growth_rate, halo_baryon_accretion_rate, integrate_smooth_halo_trajectory,
                                    shoot_smooth_halo_trajectory, smooth_halo_growth_rate)
from .reionization import uv_suppression_equilibrium as uv_suppression_mass_only
from .cosmology import FlatLCDM, MENON_POWER_2024, interpolate_tree_onto_grid as _shared_interpolate
from .processes.halo_structure import virial_radius_velocity as _shared_virial
from .reionization import s as _okamoto_step
from .spin import epsilon_from_spin
from .utils import time_at_z, z_at_time
from .paper_reservoir_params import PAPER_PARAMS

# Sourced from paper_reservoir_params.yaml (via PAPER_PARAMS) rather than
# hardcoded here, so that every fiducial value used across this module's
# many function-signature defaults stays in exactly one place -- a stale,
# independently-hardcoded eta_acc default drifted out of sync with the
# paper's own stated fiducial for a period before being caught (see
# docs/2026_paper_session_code_catalogue.md). See paper_reservoir_params.py
# for the full parameter set and its documentation.
F_B_FIDUCIAL = PAPER_PARAMS.f_b  # cosmic baryon fraction
M_HOT_FIDUCIAL = PAPER_PARAMS.M_hot  # Msun; cold/hot-mode transition mass (Eq. coldhot)
PHI_COLDHOT_FIDUCIAL = PAPER_PARAMS.phi_coldhot  # dimensionless step sharpness (Eq. coldhot)
LAMBDA_MEDIAN_FIDUCIAL = PAPER_PARAMS.lam_median  # Bullock et al. (2001) median halo spin parameter
DELTA_VIR_FIDUCIAL = PAPER_PARAMS.delta_vir  # overdensity (relative to rho_crit) defining R_vir


def virial_radius_velocity(M_halo_msun, z, omega_m, omega_lambda, H0_km_s_mpc, delta_vir=DELTA_VIR_FIDUCIAL):
    """
    R_vir (cm), V_vir (cm/s) for a halo of mass M_halo_msun at redshift z,
    via M_halo = (4/3)*pi*delta_vir*rho_crit(z)*R_vir^3 (delta_vir=200,
    relative to the critical density) and V_vir = sqrt(G*M_halo/R_vir).
    """
    return _shared_virial(np.asarray(M_halo_msun, dtype=float) * Msun_g, z, FlatLCDM(omega_m, omega_lambda, H0_km_s_mpc), delta_vir)


def low_spin_available_fraction(
    M_enc_msun, M_halo_msun, z, R_nuc_pc=100.0, lam_median=LAMBDA_MEDIAN_FIDUCIAL, sigma_lnj=0.5,
    omega_m=None, omega_lambda=None, H0_km_s_mpc=MENON_POWER_2024.H0_km_s_mpc,
):
    """
    f_avail(M_enc, M_halo, z): the fraction of a galaxy's gas whose
    specific angular momentum j is low enough to circularize within
    R_nuc, given the enclosed mass M_enc there -- the mechanism that
    replaces an ad hoc galaxy-to-nucleus transport timescale with an
    angular-momentum selection.

    A gas parcel with specific angular momentum j circularizes at
    R_circ = j^2/(G*M_enc) (Keplerian, v_circ^2=GM_enc/R_circ,
    j=v_circ*R_circ); only parcels with R_circ <= R_nuc can reach the
    nuclear region, i.e. j <= j_thresh = sqrt(G*M_enc*R_nuc). Assuming
    specific angular momentum across gas parcels is log-normal with
    median j_gas = lambda*sqrt(2)*V_vir*R_vir (the halo's own bulk
    specific angular momentum, Bullock et al. 2001 normalization,
    lambda=0.035 the fiducial median) and log-normal width sigma_lnj (a
    free parameter -- unlike lambda's halo-to-halo scatter, which is a
    different, better-constrained quantity, the parcel-to-parcel spread
    within one halo's gas is not; treated as a free parameter here, to be
    explored rather than assumed), the fraction below threshold is the
    log-normal CDF:

        f_avail = Phi( ln(j_thresh/j_gas) / sigma_lnj )

    Critically, j_thresh grows only as sqrt(M_enc), so f_avail shrinks as
    the nuclear reservoir grows -- this is what breaks the runaway
    feedback loop that resulted from feeding the *entire* galaxy-scale
    M_gas into the R_nuc=100 pc free-fall time directly (t_ff crashing as
    M_enc grew unboundedly): only ever a self-limiting fraction of the
    galaxy's gas is treated as nuclear-available at all.
    """
    omega_m = OMEGA_M_FIDUCIAL if omega_m is None else omega_m
    omega_lambda = OMEGA_LAMBDA_FIDUCIAL if omega_lambda is None else omega_lambda

    M_halo_msun = np.asarray(M_halo_msun, dtype=float)
    has_halo = M_halo_msun > 0
    M_halo_safe = np.where(has_halo, M_halo_msun, 1.0)  # dummy value, never used below (see has_halo guard)

    R_vir_cm, V_vir_cms = virial_radius_velocity(M_halo_safe, z, omega_m, omega_lambda, H0_km_s_mpc)
    j_gas = lam_median * np.sqrt(2.0) * V_vir_cms * R_vir_cm

    M_enc_g = np.maximum(np.asarray(M_enc_msun, dtype=float), 0.0) * Msun_g
    R_nuc_cm = R_nuc_pc * pc_cm
    j_thresh = np.sqrt(G * M_enc_g * R_nuc_cm)

    j_gas_safe = np.where(j_gas > 0, j_gas, 1.0)
    j_thresh_safe = np.where(j_thresh > 0, j_thresh, 1e-300)
    x = np.log(j_thresh_safe / j_gas_safe) / sigma_lnj
    f_avail = 0.5 * (1.0 + erf(x / np.sqrt(2.0)))
    # No host halo yet (e.g. a tree's pre-formation frozen prefix, where
    # pymctrees_adapter zeroes M_halo): there is no established potential
    # to set j_gas at all, so nothing should be treated as nuclear-available
    # yet, rather than falling back on whatever j_gas=nan/0 happens to
    # produce through the safety guards above.
    return np.where(has_halo, f_avail, 0.0)



# Menon & Power (2024) cosmology, matching the tree ensembles' own config
# (foraois/config/menon_power_2024.yml) -- see smooth_halo_growth_rate.
OMEGA_M_FIDUCIAL = PAPER_PARAMS.omega_m
OMEGA_LAMBDA_FIDUCIAL = PAPER_PARAMS.omega_lambda






def interpolate_tree_onto_grid(tree_mass_msun, tree_redshift, target_redshift):
    """
    Interpolates a tree's main-progenitor mass history (`tree_mass_msun`,
    shape (N, n_tree), chronological -- ascending cosmic time -- against
    `tree_redshift`, shape (n_tree,)) onto `target_redshift` (e.g. the
    uniform grid a smooth trajectory's own reservoir integration uses),
    in cosmic time (not redshift -- the natural variable for this
    integration, see the paper's own "the exponential black-hole growth
    law and the galaxy reservoir evolution are evaluated on the same
    physical clock"). Linear in cosmic time; masses below the tree's own
    resolution limit are already 0 (see pymctrees_adapter's own
    pre-formation masking) and interpolate smoothly into the first
    resolved value, not discontinuously -- no separate masking needed here.

    Returns an (N, len(target_redshift)) array. `target_redshift`'s own
    endpoints must lie within [tree_redshift.min(), tree_redshift.max()]
    (raises via np.interp's own extrapolation-as-clipping otherwise --
    callers should choose target_redshift bracketed by the tree's own
    z_seed/z_anchor).
    """
    return _shared_interpolate(tree_mass_msun, tree_redshift, target_redshift)



def run_reservoir_paper(
    halo_mass, redshift, seed_mass, f_b=F_B_FIDUCIAL,
    epsilon_sf=PAPER_PARAMS.epsilon_sf, a_star=None, epsilon=None,
    chi_crit=PAPER_PARAMS.chi_crit, epsilon_f=PAPER_PARAMS.epsilon_f, eta_acc=PAPER_PARAMS.eta_acc,
    R_nuc_pc=PAPER_PARAMS.R_nuc_pc, compaction_boost=PAPER_PARAMS.compaction_boost,
    M_hot=M_HOT_FIDUCIAL, phi_coldhot=PHI_COLDHOT_FIDUCIAL,
    sigma_lnj=PAPER_PARAMS.sigma_lnj, lam_median=LAMBDA_MEDIAN_FIDUCIAL,
    gas_mass0=PAPER_PARAMS.gas_mass0, stars_mass0=PAPER_PARAMS.stars_mass0,
    halo_growth_rate=None,
    stellar_winds=PAPER_PARAMS.stellar_winds, eta_sn_scale=PAPER_PARAMS.eta_sn_scale,
):
    """
    Integrates the paper's own gas/star/BH reservoir ODEs (Eqs. gas,
    stars, bh_growth_general) forward along a GIVEN halo trajectory
    (`halo_mass`, shape (N, n) or (n,); `redshift`, shape (n,), shared,
    chronological -- ascending cosmic time / descending z). `halo_mass`
    may be a smooth trajectory (shoot_smooth_halo_trajectory) or a real
    merger-tree main-progenitor branch already interpolated onto this
    function's own redshift grid (interpolate_tree_onto_grid) -- "No
    additional intermediate progenitor-mass constraint is imposed"
    (Section "Merger-tree assembly histories"): the raw tree mass is
    substituted directly, unmasked.

    seed_mass : (N,) array or scalar -- black hole mass at the first
    (z_seed) step. Growth is always "hobbs_slimdisk"'s physics (Hobbs
    enclosed-mass free-fall nuclear supply + graded chi_crit
    super-Eddington cap + King 2003 feedback); chi_crit -> infinity (in
    practice, STRICT_EDDINGTON_CHI_CRIT below) reproduces "strict
    Eddington-limited growth" (Eq. strict_eddington) exactly -- see
    black_holes_growth_slimdisk.bh_growth_step_slimdisk's docstring (its
    own r_crit parameter is this same quantity, named chi_crit in the
    paper to avoid a symbol collision). chi_crit=1 does NOT do this: it
    makes the boundaries M1=A_bh/(kappa_edd*chi_crit) and
    M2=A_bh/kappa_edd coincide exactly, collapsing the genuine
    Eddington-limited regime to zero width and leaving growth equal to
    the raw, uncapped supply rate A_bh at every mass -- checked directly,
    this was a real bug in an earlier version of critical_seed_paper's
    own default (see STRICT_EDDINGTON_CHI_CRIT's comment). The fiducial
    chi_crit=10 is the default here (Section "Integration of the
    reservoir equations"), a genuine graded super-Eddington cap;
    critical-seed boundary calculations (critical_seed_paper below) pass
    chi_crit=STRICT_EDDINGTON_CHI_CRIT instead.

    a_star/epsilon: at most one may be given. epsilon=0.1 (the default
    here if neither is given) is the paper's own fiducial radiative
    efficiency, used as a free parameter in its own right -- independent
    of the a_star-derived value used specifically for the Novikov-Thorne
    spin/angular-momentum sensitivity scan (item 1a of the 2026 plots
    list).

    M_hot/phi_coldhot: the cold/hot-mode transition parameters entering
    zeta_ch (cold_hot_mode_suppression above), applied alongside UV
    suppression to the nuclear inflow below.

    sigma_lnj/lam_median: the low-spin-available-fraction parameters
    (low_spin_available_fraction above) that set what fraction of the
    galaxy-scale gas reservoir M_gas is actually available to the nuclear
    region (M_gas_nuc = f_avail*M_gas) for both the black hole's own
    supply and nuclear star formation -- both draw on this same,
    self-limiting nuclear subset and the same t_ff, not the full,
    unboundedly-growing galaxy reservoir directly (see the module
    docstring for why the latter produced a runaway).

    halo_growth_rate : optional (N, n) array, Msun/Gyr, already on this
    function's own step grid. If given, used directly as Mdot_halo for
    Mdot_b = f_b*Mdot_halo (Eq. inflow) instead of a rate derived from
    `halo_mass` itself -- zeta_UV (uv_suppression_mass_only) and zeta_ch
    (cold_hot_mode_suppression) both depend on M_halo and z only, not on
    this rate at all. When `halo_mass` is a real tree's
    main-progenitor mass, this should be grumpy_halo_growth_rate's output
    (computed from the tree's own *raw* native-grid mass history before
    interpolate_tree_onto_grid, then evaluated on this function's target
    redshift grid) -- see that function's docstring for why a rate has to
    be estimated this way at all. If omitted, falls back to
    smooth_halo_growth_rate(halo_mass, redshift) evaluated directly on
    this function's own grid, appropriate only when `halo_mass` is smooth
    by construction (e.g. shoot_smooth_halo_trajectory's output), since
    that closed-form rate has no notion of a real tree's merger jumps.

    stellar_winds / eta_sn_scale : supernova/stellar-wind outflow, in
    addition to the King (2003) AGN wind. Reuses Ashvini's own
    supernovae_feedback.mass_loading_factor (Menon & Power 2024,
    eta ~ M_halo^(-1/3) (1+z)^(-1/2)) in its metal-poor limit
    (stellar_metallicity=0, appropriate at z>5), applied instantaneously
    to the star-formation rate: Mdot_out,SN = eta_sn_scale * eta(M_halo,z)
    * Mdot_star, with Mdot_star the (nuclear) star-formation rate, removed
    only from gas outside R_nuc and capped at that gas per step.
    eta_sn_scale=0 (or stellar_winds=False) recovers the AGN-only model
    exactly.

    Returns a dict: bh_mass, gas_mass, stars_mass, halo_mass, cosmic_time,
    redshift (each (N, n) except cosmic_time/redshift, shape (n,)), plus
    mdot_in/mdot_out (each (N, n)) for the outflow/inflow crossing-redshift
    diagnostic (item 4 of the 2026 plots list).
    """
    if a_star is not None and epsilon is not None:
        raise ValueError("run_reservoir_paper: pass at most one of a_star, epsilon.")

    halo_mass = np.atleast_2d(np.asarray(halo_mass, dtype=float))
    N, n = halo_mass.shape
    redshift = np.asarray(redshift, dtype=float)
    cosmic_time = time_at_z(redshift)

    if epsilon is not None:
        kappa_edd = bh_slimdisk.eddington_rate_std_per_unit_mass(epsilon)
    elif a_star is not None:
        kappa_edd = bh_slimdisk.eddington_rate_std_per_unit_mass(epsilon_from_spin(a_star))
    else:
        kappa_edd = bh_slimdisk.eddington_rate_std_per_unit_mass(PAPER_PARAMS.epsilon)  # paper's own fiducial epsilon

    gas_mass = np.zeros((N, n))
    stars_mass = np.zeros((N, n))
    bh_mass = np.zeros((N, n))
    mdot_in = np.zeros((N, n))
    mdot_out = np.zeros((N, n))
    mdot_out_sn = np.zeros((N, n))
    A_bh_hist = np.zeros((N, n))  # nuclear BH accretion supply (pre-cap), Msun/Gyr -- diagnostic only

    gas_mass[:, 0] = gas_mass0
    stars_mass[:, 0] = stars_mass0
    bh_mass[:, 0] = seed_mass

    # halo_growth_rate feeds Mdot_b = f_b*Mdot_halo only (zeta_UV/zeta_ch
    # are both M_halo/z-only, see uv_suppression_mass_only). If the
    # caller didn't supply one, fall back to the closed-form
    # smooth_halo_growth_rate(halo_mass, z) -- only correct when
    # halo_mass is already smooth by construction (no merger jumps for
    # it to mishandle). A caller running on a real tree's mass history
    # must pass grumpy_halo_growth_rate's output explicitly; see this
    # function's own docstring.
    if halo_growth_rate is None:
        halo_growth_rate = smooth_halo_growth_rate(halo_mass, redshift)
    else:
        halo_growth_rate = np.atleast_2d(np.asarray(halo_growth_rate, dtype=float))

    for j in range(1, n):
        dt = cosmic_time[j] - cosmic_time[j - 1]
        z_mid = 0.5 * (redshift[j - 1] + redshift[j])
        hm_prev = halo_mass[:, j - 1]
        gm_prev = gas_mass[:, j - 1]
        sm_prev = stars_mass[:, j - 1]
        bh_prev = bh_mass[:, j - 1]

        # --- Eq. halo_accretion / Eq. inflow / Eq. coldhot ---
        halo_growth_rate_mid = halo_growth_rate[:, j - 1]
        mdot_b = f_b * halo_growth_rate_mid
        zeta_uv = uv_suppression_mass_only(np.full(N, z_mid), hm_prev)
        zeta_ch = cold_hot_mode_suppression(hm_prev, M_hot=M_hot, phi=phi_coldhot)
        A_acc = zeta_uv * zeta_ch * mdot_b  # Mdot_in, Msun/Gyr
        mdot_in[:, j] = A_acc

        # --- low-spin selection: only a fraction of the galaxy-scale gas
        # reservoir is available to the nuclear region at all (see module
        # docstring/low_spin_available_fraction). The angular-momentum
        # threshold is set by the *full* galaxy-scale enclosed mass
        # (M_BH+M_gas+M_star, the total baryonic reservoir the halo has
        # built up so far), not by the already-nuclear subset this
        # fraction itself produces: feeding the nuclear subset back into
        # its own threshold is an unstable fixed point (a small
        # perturbation downward shrinks the threshold, which shrinks the
        # available fraction further, collapsing to zero within a few
        # steps -- checked directly). The full reservoir grows
        # monotonically and gives a stable, self-limiting threshold instead.
        M_enc_full_prev = bh_prev + gm_prev + sm_prev
        f_avail = low_spin_available_fraction(
            M_enc_full_prev, hm_prev, z_mid, R_nuc_pc=R_nuc_pc, lam_median=lam_median, sigma_lnj=sigma_lnj
        )
        gas_nuc_prev = f_avail * gm_prev

        # --- shared nuclear clock: Eq. tff, M_enc = M_BH+M_gas_nuc+M_star ---
        M_enc_prev = bh_prev + gas_nuc_prev + sm_prev
        t_ff = bh_slimdisk.time_freefall_enclosed(M_enc_prev, R_nuc_pc=R_nuc_pc)

        # --- Eq. bh_growth_general / accretion_supply (Hobbs nuclear supply, same t_ff) ---
        A_bh = eta_acc * (gas_nuc_prev / t_ff) * compaction_boost**2
        A_bh_hist[:, j] = A_bh
        bh_new = bh_slimdisk.bh_growth_step_slimdisk(bh_prev, A_bh, kappa_edd, chi_crit, dt)
        bh_mass[:, j] = np.maximum(bh_new, 0.0)
        bh_growth_rate = (bh_mass[:, j] - bh_prev) / dt

        # --- Eq. feedback (King 2003 AGN wind, instantaneous) ---
        wind_rate = bh_slimdisk.king_agn_wind_rate(
            bh_growth_rate, halo_mass=hm_prev, redshift=z_mid, epsilon_f=epsilon_f
        )
        mdot_out[:, j] = wind_rate

        # --- Eq. stars: dStar/dt = Gas_nuc/t_star, t_star = t_ff/epsilon_sf (same nuclear reservoir/clock as the BH) ---
        sfr = gas_nuc_prev / (t_ff / epsilon_sf)

        # --- Eq. gas: dGas/dt = Mdot_in - Mdot_star - Mdot_BH - Mdot_out (full galaxy reservoir depleted, not just the nuclear subset) ---
        if stellar_winds:
            # driver: SFR of stars formed inside R_nuc (nuclear-only star formation);
            # sink: gas OUTSIDE R_nuc only (gas inside R_nuc is never lost to the
            # wind), capped at what that extranuclear gas can supply this step
            gas_ext_prev = np.maximum(gm_prev - gas_nuc_prev, 0.0)
            sn_wind = eta_sn_scale * sn.mass_loading_factor(z_mid, hm_prev, 0.0) * sfr
            sn_wind = np.minimum(sn_wind, gas_ext_prev / dt)
        else:
            sn_wind = np.zeros(N)
        mdot_out[:, j] = wind_rate + sn_wind
        mdot_out_sn[:, j] = sn_wind
        gas_new = gm_prev + dt * (A_acc - sfr - bh_growth_rate - wind_rate - sn_wind)
        gas_mass[:, j] = np.maximum(gas_new, 0.0)
        stars_mass[:, j] = sm_prev + dt * sfr

    return dict(
        bh_mass=bh_mass, gas_mass=gas_mass, stars_mass=stars_mass,
        halo_mass=halo_mass, cosmic_time=cosmic_time, redshift=redshift,
        mdot_in=mdot_in, mdot_out=mdot_out, mdot_out_sn=mdot_out_sn,
        A_bh=A_bh_hist, kappa_edd=float(np.asarray(kappa_edd).item()) if np.asarray(kappa_edd).size == 1 else kappa_edd,
    )


STRICT_EDDINGTON_CHI_CRIT = PAPER_PARAMS.strict_eddington_chi_crit
# bh_growth_step_slimdisk's own docstring and test suite
# (test_slimdisk_reduces_to_pznk11_two_regime_model_as_rcrit_to_infinity)
# establish that "strict Eddington-limited growth" -- dM/dt =
# min(A_bh, kappa_edd*M), no super-Eddington throttling ever engaging --
# is recovered as chi_crit -> infinity, NOT at chi_crit=1. At chi_crit=1,
# M1=A_bh/(kappa_edd*chi_crit) equals M2=A_bh/kappa_edd exactly, so the
# genuine Eddington-limited (exponential, kappa_edd-dependent) regime
# between them has zero width, and the two remaining branches both
# evaluate to A_bh identically -- i.e. dM/dt=A_bh (the raw, UNCAPPED
# supply rate) for every black hole mass, completely independent of
# kappa_edd/epsilon. Checked directly: at chi_crit=1, growth is bit-for-
# bit identical across epsilon=0.057/0.1/0.32, whereas at chi_crit=1e12 it
# correctly reduces to min(A_bh, kappa_edd*M) (verified against
# main._bh_growth_step's own two-regime solver, matching the existing
# test suite's own r_crit=1e12 convention for this limit). This was a
# real, previously undiscovered bug in this function's own former
# chi_crit=1.0 default -- every M_seed,crit computed against that default
# was actually uncapped supply-limited growth, not Eddington-limited
# growth as the paper describes and as this function's own prior
# docstring claimed.


def critical_seed_paper(
    halo_mass, redshift, f_bh=PAPER_PARAMS.f_bh, seed_mass_lo=1.0, seed_mass_hi=1.0e8, n_iter=50,
    chi_crit=STRICT_EDDINGTON_CHI_CRIT, runner=None, **run_kwargs,
):
    """
    Vectorised bisection for M_seed,crit against run_reservoir_paper --
    the paper-specific analogue of ashvini.critical_seed.critical_seed,
    using this module's own tree-based gas supply/zeta/shared-t_ff physics
    instead of main.run_forest()'s general-purpose model. See
    critical_seed.critical_seed's docstring for the definition
    (M_BH(z_anchor;M_seed,crit) = f_bh*M_star(z_anchor) under strict
    Eddington-limited growth) and the rationale for a straight bisection
    being well-posed here.

    chi_crit defaults to STRICT_EDDINGTON_CHI_CRIT (see that constant's
    own comment for why chi_crit=1.0, this function's former default, was
    wrong): pass an explicit finite chi_crit only to deliberately study a
    graded super-Eddington cap, not to represent "strict Eddington".

    runner : callable, optional
        Reservoir integrator with run_reservoir_paper's calling convention
        (default run_reservoir_paper); e.g. reservoir_stock.run_reservoir_stock.

    Returns (M_seed_crit, never_reaches_target, already_above_at_lo), same
    semantics as critical_seed.critical_seed.
    """
    halo_mass = np.atleast_2d(halo_mass)
    N = halo_mass.shape[0]
    run = run_reservoir_paper if runner is None else runner

    def excess(seed_mass):
        result = run(halo_mass, redshift, seed_mass, chi_crit=chi_crit, **run_kwargs)
        return result["bh_mass"][:, -1] - f_bh * result["stars_mass"][:, -1]

    lo = np.full(N, float(seed_mass_lo))
    hi = np.full(N, float(seed_mass_hi))

    excess_lo = excess(lo)
    excess_hi = excess(hi)
    already_above_at_lo = excess_lo > 0.0
    never_reaches_target = excess_hi < 0.0

    for _ in range(n_iter):
        mid = np.sqrt(lo * hi)
        excess_mid = excess(mid)
        go_higher = excess_mid < 0.0
        lo = np.where(go_higher, mid, lo)
        hi = np.where(go_higher, hi, mid)

    M_seed_crit = np.sqrt(lo * hi)
    unresolved = never_reaches_target | already_above_at_lo
    M_seed_crit = np.where(unresolved, np.nan, M_seed_crit)
    return M_seed_crit, never_reaches_target, already_above_at_lo
