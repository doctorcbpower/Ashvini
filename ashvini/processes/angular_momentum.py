"""
Angular momentum selects which infalling gas settles where.

Gas arriving in a step (a cohort) has specific angular momentum j drawn from a lognormal distribution about the halo's median

    j_med = lambda sqrt(2) V_vir R_vir,        ln j ~ Normal(ln j_med, sigma_lnj).

Two scales compete for it. The gas that can follow a circular orbit inside radius R, with enclosed mass M, has

    j < j_th(R) = sqrt(G M(<R) R),

so the fraction of a cohort that is captured inside R is the lognormal distribution function at j_th. The galaxy radius is
the first cut (what is not captured stays out as 'unavailable' gas). The second cut is at the nuclear radius: gas of the
captured cohort with j below the nuclear threshold moves from the galaxy reservoir to the nuclear one. Each cohort keeps the
range of j it still holds, because the threshold changes as the nucleus grows: a falling threshold moves nothing and a
rising one releases gas that was held back earlier.
"""
import numpy as np
from scipy.special import ndtr

from ..constants import G, Msun_g
from ..paper_reservoir import OMEGA_M_FIDUCIAL, OMEGA_LAMBDA_FIDUCIAL, LAMBDA_MEDIAN_FIDUCIAL, virial_radius_velocity


def median_specific_angular_momentum(halo_mass, z, lam_median=LAMBDA_MEDIAN_FIDUCIAL, H0_km_s_mpc=67.8):
    """j_med = lambda sqrt(2) V_vir R_vir (cm^2/s); 0 where there is no halo."""
    halo_mass = np.asarray(halo_mass, dtype=float)
    has = halo_mass > 0
    R, V = virial_radius_velocity(np.where(has, halo_mass, 1.0), z, OMEGA_M_FIDUCIAL, OMEGA_LAMBDA_FIDUCIAL, H0_km_s_mpc)
    return np.where(has, lam_median * np.sqrt(2.0) * V * R, 0.0)


def ln_median_j(halo_mass, z, lam_median):
    """ln j_med, with ln 1 = 0 where there is no halo (the value is never used there)."""
    j_med = median_specific_angular_momentum(halo_mass, z, lam_median)
    return np.log(np.where(j_med > 0, j_med, 1.0))


def ln_jthresh(M_enc_msun, R_cm):
    """ln sqrt(G M_enc R) (cgs); -inf where M_enc <= 0."""
    M = np.maximum(np.asarray(M_enc_msun, dtype=float), 0.0)
    with np.errstate(divide="ignore"):
        out = 0.5 * (np.log(G) + np.log(np.where(M > 0, M, 1.0) * Msun_g) + np.log(R_cm))
    return np.where(M > 0, out, -np.inf)


def ln_j_threshold(M_enc_msun, R_cm, has_halo):
    """ln j_th for the mass enclosed within R; -inf where the halo does not exist (nothing is captured)."""
    return np.where(has_halo, ln_jthresh(M_enc_msun, R_cm), -np.inf)


def captured_fraction(ln_j_th, ln_j_med, sigma_lnj, has_halo):
    """Fraction of a cohort with j below the threshold: Phi[(ln j_th - ln j_med) / sigma_lnj]; 0 where there is no halo."""
    return np.where(has_halo, ndtr((ln_j_th - ln_j_med) / sigma_lnj), 0.0)


def nuclear_transfer(m, ln_jmed, F_up, F_cur, cut, ln_jt_nuc, sigma_lnj, n_active):
    """
    Move to the nucleus the galaxy gas whose j lies below the nuclear threshold, keeping each cohort's
    history.

    Cohort k arrived with j ~ LogNormal(ln_jmed[k], sigma_lnj) truncated at j < j_gal (the galaxy cut then),
    so its gas has j in (exp(cut[k]), exp(ln a_k)) with CDF values (F_cur[k], F_up[k]) for the untruncated
    distribution. Raising the nuclear cut to b moves the fraction (F(b) - F_cur) / (F_up - F_cur) of what is
    left; a cut never decreases, so a later fall in the threshold moves nothing and a later rise releases
    previously inaccessible gas. ``m``, ``F_cur`` and ``cut`` are updated in place; returns the mass moved
    per halo.
    """
    N = m.shape[0]
    T = np.zeros(N)
    sl = slice(0, n_active)
    need = (ln_jt_nuc[:, None] > cut[:, sl]) & (m[:, sl] > 0)
    ii, cc = np.nonzero(need)
    if ii.size == 0:
        return T
    b = ln_jt_nuc[ii]
    up = F_up[ii, cc]
    old = F_cur[ii, cc]
    new = np.minimum(ndtr((b - ln_jmed[ii, cc]) / sigma_lnj), up)
    denom = up - old
    frac = np.clip(np.where(denom > 0, (new - old) / np.where(denom > 0, denom, 1.0), 1.0), 0.0, 1.0)
    moved = m[ii, cc] * frac
    m[ii, cc] -= moved
    F_cur[ii, cc] = np.maximum(new, old)
    cut[ii, cc] = b
    np.add.at(T, ii, moved)
    return T
