"""
The critical seed: the smallest black hole seed mass that, by the end of the run, has grown to a fraction f_BH of the stellar
mass of its host.

The target is F(M_seed) = M_BH / (f_BH M_star) - 1 at the last grid node. The root is found by bisection in ln M_seed, with
the model of ``paper_drivers.hzbh.model`` run on every halo at each trial seed. F is assumed to cross zero once;
``single_crossing_report`` tests that on a grid of seeds.

Both functions take the keywords of ``model.run`` (``PARAMETERS`` names, and ``halo_growth_rate`` for inflow='rate').
"""
import numpy as np

from ashvini.paper_reservoir import F_B_FIDUCIAL
from ashvini.paper_reservoir_params import PAPER_PARAMS

from .model import run


def target_residual(result, f_bh):
    """F = M_BH(final) / (f_BH M_star,tot(final)) - 1, per halo."""
    return result["bh_mass"][:, -1] / (f_bh * result["stars_mass"][:, -1]) - 1.0


def critical_seed(halo_mass, redshift, f_bh=PAPER_PARAMS.f_bh, seed_mass_lo=1e-2, seed_mass_hi=None, n_iter=40,
                  return_F=False, **model_kwargs):
    """
    M_seed,crit by bisection in ln M_seed on F at the last grid point. The bracket runs from ``seed_mass_lo`` to
    ``seed_mass_hi`` (default 2 f_BH f_b M_halo,final, the seed that would be the whole target alone).
    Returns (M_seed_crit, never_reaches_target, already_above_at_lo), plus F at the solution if ``return_F``.
    """
    halo_mass = np.atleast_2d(halo_mass)
    N = halo_mass.shape[0]
    lo = np.full(N, float(seed_mass_lo))
    hi = (2.0 * f_bh * F_B_FIDUCIAL * halo_mass[:, -1]) if seed_mass_hi is None else np.full(N, float(seed_mass_hi))

    def F(seed):
        return target_residual(run(halo_mass, redshift, seed, **model_kwargs), f_bh)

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


def single_crossing_report(halo_mass, redshift, f_bh=PAPER_PARAMS.f_bh, n_grid=33, seed_mass_lo=1e-2, **model_kwargs):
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
        Fm[:, i] = target_residual(run(halo_mass, redshift, seeds[:, i], **model_kwargs), f_bh)
    sign = np.sign(Fm)
    n_changes = (sign[:, 1:] != sign[:, :-1]).sum(axis=1)
    max_decrease = np.maximum(0.0, (Fm[:, :-1] - Fm[:, 1:])).max(axis=1)
    return dict(n_sign_changes=n_changes, max_decrease=max_decrease, seeds=seeds, F=Fm)
