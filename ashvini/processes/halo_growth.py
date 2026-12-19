"""
How a halo's mass grows. Two kinds of growth history feed the reservoir models:

    smooth   the Fakhouri, Ma & Boylan-Kolchin (2010) mean accretion rate, integrated along a trajectory that is shot to a
             chosen mass at the anchor redshift (``smooth_halo_growth_rate`` ... ``shoot_smooth_halo_trajectory``);
    tree     the rate of a real merger tree's main progenitor, smoothed with the recipe of Kravtsov & Manwadkar (2022)
             (``grumpy_halo_growth_rate``). Putting a tree's masses on a model grid is ``ashvini.cosmology.interpolate_tree_onto_grid``.

Masses are in Msun, rates in Msun/Gyr and times in Gyr, as the trees are.
"""
import numpy as np
from scipy.interpolate import CubicSpline

from ..cosmology import MENON_POWER_2024
from ..paper_reservoir_params import PAPER_PARAMS
from ..utils import time_at_z, z_at_time


def smooth_halo_growth_rate(M_halo_msun, z, omega_m=MENON_POWER_2024.omega_m, omega_lambda=MENON_POWER_2024.omega_lambda):
    """
    dM_halo/dt (Msun/Gyr): the Fakhouri, Ma & Boylan-Kolchin (2010, MNRAS
    406, 2267) mean halo mass accretion rate fit (their Eq. 2),

        dM/dt [Msun/yr] = 46.1 * (M_halo/1e12)^1.1 * (1+1.11z)
                           * sqrt(Omega_m*(1+z)^3 + Omega_Lambda)

    NOT the paper's own Eq. halo_accretion (a much weaker, near-z-
    independent specific rate that, taken at face value, barely grows a
    halo at all between z=25 and z=5 -- checked directly: integrating it
    gives M_halo(z=25)/M_halo(z=5) ~ 0.94 for a fiducial 5e10 Msun halo,
    two orders of magnitude too flat for real hierarchical assembly, e.g.
    against this FMBK10 rate's own implied growth or basic H(z) scaling).
    ashvini.pymctrees_adapter.build_forest_for_bin's own module docstring,
    and docs/2026_paper_session_code_catalogue.md's description of the
    lost standalone prototype's ashvini_cosmology.py, both independently
    name FMBK10 (via Dave, Finlator & Oppenheimer 2012) as what the
    original calculation actually used -- Eq. halo_accretion in the
    current paper draft is very likely a transcription error from an
    earlier drafting pass, not what produced the paper's existing
    reported numbers; worth fixing in the paper text itself, separately
    from this module.
    """
    M_halo_msun = np.asarray(M_halo_msun, dtype=float)
    rate_per_yr = 46.1 * (M_halo_msun / 1.0e12) ** 1.1 * (1.0 + 1.11 * z) * np.sqrt(
        omega_m * (1.0 + z) ** 3 + omega_lambda
    )
    return rate_per_yr * 1.0e9  # Msun/yr -> Msun/Gyr


def halo_baryon_accretion_rate(M_halo_msun, z, f_b=PAPER_PARAMS.f_b, **fmbk10_kwargs):
    """Mdot_b (Msun/Gyr): the baryonic share (universal fraction f_b) of smooth_halo_growth_rate."""
    return f_b * smooth_halo_growth_rate(M_halo_msun, z, **fmbk10_kwargs)


def integrate_smooth_halo_trajectory(M_halo_seed_msun, z_seed, z_anchor, n_steps=400, **fmbk10_kwargs):
    """
    Forward-integrates the smooth halo trajectory M_halo(z) from
    (M_halo_seed_msun, z_seed) down to z_anchor via smooth_halo_growth_rate
    (RK4, uniform in cosmic time).

    Returns (M_halo_msun, redshift, cosmic_time), each shape (n_steps+1,),
    chronological (ascending cosmic time / descending redshift -- index 0
    = z_seed, index -1 = z_anchor), matching main.run_forest()'s own
    halo_mass/redshift convention.
    """
    t_seed = float(time_at_z(np.array([z_seed]))[0])
    t_anchor = float(time_at_z(np.array([z_anchor]))[0])
    t_grid = np.linspace(t_seed, t_anchor, n_steps + 1)

    def rate(t, m):
        z = float(z_at_time(np.array([t]))[0])
        return smooth_halo_growth_rate(max(m, 0.0), z, **fmbk10_kwargs)

    M = np.empty(n_steps + 1)
    M[0] = M_halo_seed_msun
    for j in range(n_steps):
        dt = t_grid[j + 1] - t_grid[j]
        t0, t1 = t_grid[j], t_grid[j] + dt
        k1 = rate(t0, M[j])
        k2 = rate(t0 + 0.5 * dt, M[j] + 0.5 * dt * k1)
        k3 = rate(t0 + 0.5 * dt, M[j] + 0.5 * dt * k2)
        k4 = rate(t1, M[j] + dt * k3)
        M[j + 1] = M[j] + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

    redshift = z_at_time(t_grid)
    return M, redshift, t_grid


def shoot_smooth_halo_trajectory(
    M_halo_target_msun, z_seed=25.0, z_anchor=5.0, n_steps=400,
    seed_lo=1.0, seed_hi=None, tol=1e-3, max_iter=60, **fmbk10_kwargs,
):
    """
    Bisects on the z_seed initial halo mass so forward integration of
    smooth_halo_growth_rate lands within `tol` (fractional) of
    M_halo_target_msun at z_anchor -- the paper's own "shooting" method
    for constructing a smooth assembly history anchored to a specified
    z=5 halo mass (Section "Smooth halo assembly histories").

    Growth is monotonically increasing in the initial mass (a larger
    seed mass can only grow into an equal-or-larger mass under this
    positive-definite growth rate), so M_halo_target_msun itself is a
    safe upper bracket by default.

    Returns the same (M_halo_msun, redshift, cosmic_time) as
    integrate_smooth_halo_trajectory, for the converged initial mass --
    plus a bool `converged` (False if max_iter was exhausted without
    reaching `tol`; the last trial is still returned).
    """
    if seed_hi is None:
        seed_hi = M_halo_target_msun

    lo, hi = seed_lo, seed_hi
    converged = False
    M, redshift, t_grid = None, None, None
    for _ in range(max_iter):
        mid = np.sqrt(lo * hi)
        M, redshift, t_grid = integrate_smooth_halo_trajectory(mid, z_seed, z_anchor, n_steps, **fmbk10_kwargs)
        final = M[-1]
        if abs(final / M_halo_target_msun - 1.0) < tol:
            converged = True
            break
        if final < M_halo_target_msun:
            lo = mid
        else:
            hi = mid

    return M, redshift, t_grid, converged


def grumpy_halo_growth_rate(tree_mass_msun, tree_redshift, target_redshift):
    """
    Per-halo smoothed dM_halo/dt (Msun/Gyr), following the mass-accretion-
    history smoothing recipe of Kravtsov & Manwadkar (2022, GRUMPY): fit
    each tree's own raw main-progenitor mass history (mergers included,
    not split out) with a cubic spline of log M_halo vs. log t; take that
    spline's analytic derivative to get dlnM/dlnt at the tree's own native
    time nodes; clip negative values to zero (their monotonicity
    condition -- Mdot should read zero during a real mass *decrease*,
    e.g. post-merger relaxation or stripping, never negative); re-spline
    this clipped dlnM/dlnt as a function of cosmic time t; then evaluate
    Mdot(t) = (M_halo(t)/t) * dlnM/dlnt(t) wherever needed.

    This replaces two earlier, unsuccessful attempts at getting a
    well-behaved rate out of a real (bursty) merger-tree trajectory: a
    single-step finite difference (noise-amplifying at a merger jump) and
    a fixed-physical-time trailing window (still let M_seed,crit swing
    76x between two reasonable window choices). GRUMPY's own reasoning
    for reionization/cold-hot suppression (reionization.uv_suppression's
    ratio_term, cold_hot_mode_suppression) requires a genuinely
    differentiable dM_halo/dt -- not "the accretion rate that feeds the
    reservoir" in a loose sense, but literally the time-derivative that
    falls out of differentiating the equilibrium relation
    M_gas = f_bar(M_halo, z) * M_halo. A tree's raw main-progenitor mass
    has real jump discontinuities at every resolved merger, where
    dM_halo/dt does not exist in the classical sense at all -- no
    smoothing scheme applied *after* the fact can manufacture a
    derivative a genuine discontinuity doesn't have. GRUMPY's own use
    case sidesteps this by fitting the (fixed, simulation-snapshot-
    cadence) sampled mass history with a smooth interpolant first and
    differentiating *that*, which is exactly what this function does.

    Because this is still exact interpolation through the tree's own raw
    (jumpy) mass nodes, it inherits the same fundamental limit as any
    such recipe: as the tree's own step size dz shrinks, a genuine merger
    event's mass jump spans an ever-smaller time interval, and the local
    interpolated slope there grows without bound in exactly that limit --
    checked directly (see docs/2026_paper_session_code_catalogue.md for
    the dz=0.0125 case where one tree's merger jump right at z_anchor
    produced a >100x outlier in M_seed,crit). This is not a numerical bug
    to patch away; it reflects that "smooth accretion rate" is not a
    resolution-independent quantity for a stochastic assembly history --
    exactly GRUMPY's own point in fixing their node spacing to their
    simulation's snapshot cadence rather than refining it indefinitely.
    `dz` here is therefore a genuine, disclosed resolution choice (like
    M_res), not a numerical-error control parameter to converge to zero;
    see the paper's own Section 3 for the adopted fiducial value.

    Parameters
    ----------
    tree_mass_msun : (N, n_tree) array, Msun -- a tree's raw main-
        progenitor mass history (pymctrees_adapter.build_forest_for_bin's
        `halo_masses`, NOT split into smooth/merger channels), 0 during
        any pre-formation prefix.
    tree_redshift : (n_tree,) array -- the tree's own native z_steps grid.
    target_redshift : (n,) array -- where to evaluate Mdot (e.g. the
        reservoir integration's own uniform-in-cosmic-time grid).

    Returns
    -------
    rate : (N, n) array, Msun/Gyr -- 0 wherever target_redshift falls
        outside a given tree's resolved (post-formation) range.
    """
    tree_mass_msun = np.atleast_2d(tree_mass_msun)
    N = tree_mass_msun.shape[0]
    t_native = time_at_z(tree_redshift)
    t_target = time_at_z(target_redshift)
    n_out = len(t_target)
    rate = np.zeros((N, n_out))

    for i in range(N):
        m = tree_mass_msun[i]
        alive = m > 0
        if alive.sum() < 4:
            continue  # too few resolved points to spline meaningfully
        t_alive = t_native[alive]
        m_alive = m[alive]
        order = np.argsort(t_alive)
        t_alive = t_alive[order]
        m_alive = m_alive[order]

        cs_logm = CubicSpline(np.log(t_alive), np.log(m_alive))
        dlnM_dlnt_nodes = np.clip(cs_logm(np.log(t_alive), 1), 0.0, None)
        cs_rate = CubicSpline(t_alive, dlnM_dlnt_nodes)

        in_range = (t_target >= t_alive.min()) & (t_target <= t_alive.max())
        tt = t_target[in_range]
        m_t = np.exp(cs_logm(np.log(tt)))
        dlnM_dlnt_t = np.clip(cs_rate(tt), 0.0, None)
        rate[i, in_range] = (m_t / tt) * dlnM_dlnt_t

    return rate
