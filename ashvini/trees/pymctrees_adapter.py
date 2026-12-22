"""
Adapter between pymctrees (Monte Carlo dark matter halo merger trees,
https://github.com/doctorcbpower/pymctrees) and Ashvini's own
(halo_masses, halo_growth_rates, redshifts) integration contract.

pymctrees is optional, not a hard Ashvini dependency (see _import_pymctrees
-- so CLASS/CAMB, which pymctrees needs for a real power spectrum, don't
become one transitively either). Two callers share the tree-generation
logic here:

* scripts/trees/build_trees_from_pymctrees.py -- the "offline" path: builds a
  forest once, writes it to an HDF5 file in ashvini.utils.read_trees()'
  expected layout, for later runs to read like any other input catalogue.
* run() in main.py, when run_params.yaml's basics.tree_source is
  'pymctrees' instead of 'file' -- the "live" path: generates a forest for
  the configured mass bin on every run, no intermediate file.

Both call build_forest_for_bin()/compute_growth_rates() below, so a live
run and an offline-build-then-read run with the same parameters produce
identical trees -- there's exactly one implementation of the unit/ordering
conversions, not two copies that could drift apart.

Four conversions happen in build_forest_for_bin/compute_growth_rates that
are easy to get quietly wrong, so they're each called out explicitly there:

1. pymctrees' M0/mass_history are in Msun/h (it works in Mpc/h internally);
   Ashvini's are in plain Msun. Converted via the same 'h' pymctrees derived
   from the run's own H0.
2. pymctrees grows trees *backward* in time -- z_steps runs from z0 (low
   redshift, e.g. the present day) up to z_max (high redshift, the past) --
   whereas Ashvini's run1() integrates *forward* in cosmic time. The mass
   and redshift arrays are reversed so index 0 is the earliest (highest-z)
   point.
3. halo_growth_rates no longer comes from differencing the (now
   chronological) mass array. pymctrees' build_forest_numpy/numba (as of
   the smooth_accretion/merger_mass addition) already decompose each
   step's mass change analytically into a smooth (unresolved-accretion)
   channel and a discrete merger-event channel; differencing the total
   mass instead conflated the two into one derivative that looked "noisy"
   partly because it genuinely was (real, discrete merger jumps mixed in
   with continuous accretion). halo_growth_rates is (smooth_accretion +
   merger_mass)/dt -- both channels, not just the smooth one. This is a
   deliberate choice, not an oversight: Ashvini only tracks the main-
   progenitor branch, with no separate model of a merging companion's own
   gas/stars, so excluding merger-driven mass growth from the baryon-
   accretion term would just make that dark matter's cosmic baryon budget
   vanish from the model entirely, not represent it more correctly.
   merger_mass is *also* returned separately, sparse/event-like (0 except
   at an actual merger step), for any future merger-triggered physics
   (e.g. a starburst on top of the baseline accretion-driven rate) to
   build on -- not yet consumed that way by anything in Ashvini today.
4. Zeroing out each halo's pre-formation prefix (pymctrees can't resolve a
   progenitor below M_res) is handled inside build_forest_for_bin -- see
   _mask_unresolved_prefix's docstring. smooth_accretion/merger_mass need
   no separate masking for this: pymctrees' kernels already leave them at
   0 for every step in that same prefix (checked directly -- see
   pymctrees' own test_smooth_accretion_and_merger_mass_conserve_mass_*
   tests), so reversing them the same way as halo_masses lines up for free.

Only the *live* tree_source='pymctrees' path (build_forest_live, used by
main.py's run()) gets the smooth/merger decomposition; the offline
HDF5-file path (scripts/trees/build_trees_from_pymctrees.py + tree_source='file')
still stores a single halo_growth_rates dataset with no separate merger
channel -- extending that file format is a separate, not-yet-made decision.
"""

import warnings

import numpy as np

from ..utils import time_at_z

# Empirically-derived convergence threshold on m_res/mass_bin, from a
# joint dz x M_res grid test of the z=0 stellar-to-halo mass relation
# (see docs/RESOLUTION_CONVERGENCE.md for the full study). Summary of what
# that test found, since it's counterintuitive enough to be worth
# repeating here: dz (the tree-growth timestep) has essentially NO
# independent effect on M_star once M_res is resolved finely enough (the
# three M_res=1e-5*M0 curves at dz=0.05/0.01/0.005 agreed to within ~2%);
# an apparent dz sensitivity seen in an earlier, less careful test turned
# out to be a confound of testing dz at run_params.yaml's DEFAULT
# m_res_fraction=1e-3, which is itself badly unconverged (finer M_res
# alone changed the lowest-mass-bin median M_star by ~7-8x per decade of
# M_res refinement, 1e-3 -> 1e-4 -> 1e-5, with no sign of turning over by
# 1e-5 -- i.e. full convergence was NOT established even at the finest
# M_res tested, only that 1e-3 is clearly far short of it). This constant
# is therefore a "known insufficient" floor, not a "verified converged"
# ceiling -- treat any result at or above it as unreliable at the low-mass
# end, but do not treat a smaller m_res_fraction as automatically safe
# without checking convergence for your own specific mass range.
_SPLITS_PER_STEP_WARN = 0.1


def _warn_if_timestep_noncompliant(tree_generator, cosmo_data, algorithm, m0_hunits, m_res_hunits, z0, z_max, dz, model="cdm"):
    """
    Warn if dz is too coarse for a single split per step at this m_res/M0.

    Both tree builders register at most one split per step, so the expected number of resolved splits
    per step must be small (about 0.1). For PCH08 this is the mean-field N_upper along the trajectory
    (foraois.diagnostics.expected_splits_per_step); for Zhang-Hui it is the EPS expected number of splits
    (expected_eps_splits_per_step), evaluated at M0, which is conservative at high z. A violation gives
    near-deterministic, too-early assembly at small m_res/M0 (foraois docs/PCH08_HIGH_Z_DIAGNOSTIC.md).
    """
    if m_res_hunits * 2.0 >= m0_hunits:
        return
    try:
        from foraois import diagnostics
        if algorithm == "pch08":
            _, nupper, _ = diagnostics.expected_splits_per_step(tree_generator, m0_hunits, z0, z_max, m_res_hunits, dz=dz)
            worst = float(np.nanmax(nupper))
            name = "N_upper"
        else:
            zs = np.arange(z0, z_max, dz)
            stride = max(1, len(zs) // 50)
            worst = max(diagnostics.expected_eps_splits_per_step(cosmo_data, m0_hunits, zz, zz + dz, m_res_hunits, model=model)
                        for zz in zs[::stride])
            name = "EPS expected splits per step"
    except Exception:  # a diagnostic must never stop a run
        return
    if worst > _SPLITS_PER_STEP_WARN:
        warnings.warn(
            f"build_forest_live: dz={dz:g} with m_res/M0={m_res_hunits / m0_hunits:.1e} gives a maximum {name} of "
            f"{worst:.2g} (> {_SPLITS_PER_STEP_WARN}). The tree builders register at most one split per step, so "
            "results (near-deterministic, too-early main-progenitor assembly) are not timestep-compliant. "
            "Reduce dz until the statistic of interest is stable; see foraois docs/PCH08_HIGH_Z_DIAGNOSTIC.md and "
            "docs/RESOLUTION_CONVERGENCE.md.",
            stacklevel=3,
        )


def _import_pymctrees():
    # NOTE: pymctrees was renamed to foraois upstream (doctorcbpower/foraois);
    # this function still imports the renamed package under its old local
    # name (pymctrees_io etc.) since only the two import lines below needed
    # to change to pick up foraois's fixes -- the rest of this module's
    # variable/doc naming is cosmetic and left as a separate cleanup.
    try:
        from foraois import cosmo_utils, PCHMergerTree
        from foraois.utils import io as pymctrees_io
    except ImportError as exc:
        raise ImportError(
            "foraois (formerly pymctrees) is required for tree_source='pymctrees' (or the "
            "build_trees_from_pymctrees.py script), and is not an Ashvini "
            "dependency (see the code audit, Section 7.4, for why CLASS/"
            "CAMB are kept optional). Install it with:\n"
            "    pip install -e /path/to/pymctrees[camb]   # or [class]"
        ) from exc
    return cosmo_utils, PCHMergerTree, pymctrees_io


def build_forest_for_bin(tree_generator, M0_msun, h, n_halos, z0, z_max, m_res_msun, dz, backend, rng_seed):
    """
    Grow n_halos trees for a single mass bin and return them in Ashvini's
    chronological, plain-Msun convention:
    (halo_masses, redshifts, smooth_accretion, merger_mass) --
    halo_masses/redshifts shape (n_halos, n_steps+1)/(n_steps+1,), index 0 =
    earliest (highest z); smooth_accretion/merger_mass shape
    (n_halos, n_steps) (one entry per *gap* between consecutive
    halo_masses columns, not per column -- see pymctrees'
    build_forest_numpy/numba docstrings for what they mean).
    """
    if rng_seed is not None:
        np.random.seed(rng_seed)

    M0_array_hunits = np.broadcast_to(np.asarray(M0_msun, dtype=float) * h, (n_halos,)).copy()  # Msun -> Msun/h; M0_msun is one mass or one per halo
    M_res_hunits = m_res_msun * h

    if backend == "numpy":
        mass_history, _split_events, z_steps, smooth_accretion_hunits, merger_mass_hunits = tree_generator.build_forest_numpy(
            M0_array=M0_array_hunits, z0=z0, z_max=z_max, M_res=M_res_hunits, dz=dz
        )
    elif backend == "numba":
        mass_history, z_steps, smooth_accretion_hunits, merger_mass_hunits = tree_generator.build_forest_numba(
            M0_array=M0_array_hunits, z0=z0, z_max=z_max, M_res=M_res_hunits, dz=dz
        )
    else:
        raise ValueError(f"Unknown backend '{backend}'")

    # (1) prepend M0 -- mass_history starts at the end of the first step,
    # not at z0 itself
    mass_hunits = np.concatenate([M0_array_hunits[:, None], mass_history], axis=1)

    # (2) reverse: pymctrees runs z0 (present) -> z_max (past); Ashvini
    # expects earliest (highest z) -> latest. smooth_accretion/merger_mass
    # need only a reversal, no prepend: pymctrees' raw index j is exactly
    # the gap between chronological (post-reversal) indices
    # (n_steps-1-j) and (n_steps-j), so flipping column order lines them
    # up with halo_masses' n_steps gaps directly (derived and verified
    # against pymctrees' own mass-conservation identity tests).
    mass_hunits = mass_hunits[:, ::-1]
    redshifts = z_steps[::-1].copy()
    smooth_accretion_hunits = smooth_accretion_hunits[:, ::-1]
    merger_mass_hunits = merger_mass_hunits[:, ::-1]

    # convert Msun/h -> Msun
    halo_masses = mass_hunits / h
    smooth_accretion = smooth_accretion_hunits / h
    merger_mass = merger_mass_hunits / h

    # (4) zero out each halo's pre-formation prefix: pymctrees can't
    # resolve a progenitor below M_res, so a halo whose random walk
    # doesn't reach a resolved split until some z < z_max is held at a
    # frozen placeholder mass for every earlier (higher-z) step -- this is
    # a real tree-resolution limit (worse the smaller M_res is relative to
    # the halo's own formation history, e.g. z_max=25/M_res~100 for a
    # 1e7 Msun M0 can leave >75% of the grid frozen), not a discretization
    # artifact fixable by a finer dz (checked directly: it doesn't shrink
    # with dz). Left as a nonzero placeholder mass, this reads to Ashvini
    # as a real halo sitting inert for a large fraction of cosmic time,
    # and its finite-difference growth rate is then exactly 0 there --
    # which reionization.uv_suppression divides by, an Ashvini-side bug
    # fixed separately, but the deeper issue is that this stretch
    # shouldn't be presented as "a halo with mass" at all. Zeroing it
    # represents "this halo does not exist yet" instead, which is the
    # physically correct reading of an unresolved progenitor.
    is_frozen_prefix = _mask_unresolved_prefix(halo_masses)
    halo_masses = np.where(is_frozen_prefix, 0.0, halo_masses)

    # smooth_accretion/merger_mass at gap k depend on halo_masses[:, k]
    # (the gap's earlier/chronologically-first endpoint): fully-interior
    # frozen gaps are already 0 from pymctrees itself (its kernels skip
    # the F/merger computation entirely below M_res -- verified by
    # pymctrees' own tests), but the single *formation* gap (frozen ->
    # first resolved value) is a real, pymctrees-computed nonzero value
    # that would otherwise read as a spurious "instant formation" event --
    # zeroed here for the same reason the old compute_growth_rates zeroed
    # its analogous formation-step rate: accretion should switch on
    # smoothly from the following step, not as one artificial spike.
    gap_starts_in_prefix = is_frozen_prefix[:, :-1]
    smooth_accretion = np.where(gap_starts_in_prefix, 0.0, smooth_accretion)
    merger_mass = np.where(gap_starts_in_prefix, 0.0, merger_mass)

    return halo_masses, redshifts, smooth_accretion, merger_mass


def _mask_unresolved_prefix(halo_masses):
    """
    For each halo (row), find the run of steps from index 0 (earliest
    time) that are exactly equal to the row's own first value -- pymctrees'
    frozen-placeholder signature for "not yet resolved" -- and return a
    boolean mask of that prefix (True = pre-formation, to be zeroed).
    Stops at the first step that differs from halo_masses[:, 0].
    """
    N, n_steps = halo_masses.shape
    first_val = halo_masses[:, :1]
    same_as_first = halo_masses == first_val
    # cumulative-AND from the left: True only while every step so far has
    # matched the first value, i.e. the contiguous frozen run starting at
    # index 0 (a later step that happens to coincidentally re-equal the
    # first value, after the walk has already moved on, must not count).
    return np.minimum.accumulate(same_as_first, axis=1)


def compute_growth_rates(smooth_accretion, merger_mass, redshifts):
    """
    (3) halo_growth_rates as (smooth_accretion + merger_mass)/dt, against
    Ashvini's own cosmic_time(z) (astropy Planck18), not pymctrees' H(z) --
    consistent with run1()'s own expansion history. rate[:, -1] is never
    read by run1() (its loop only ever indexes rate[:, j-1] for
    j in [1, n-1]), so it's just filled by repeating the last real value.

    Formerly this differenced the *total* halo_masses array directly
    (dm/dt) -- numerically noisy, since a discrete merger jump divided by
    one small step's dt produces an artificially huge instantaneous rate,
    all concentrated into a single step rather than reflecting the merger
    event on any physically meaningful timescale. smooth_accretion and
    merger_mass are now computed analytically inside pymctrees' tree-
    building itself (build_forest_for_bin's smooth_accretion/merger_mass,
    already the formation-step-masked, chronologically-ordered channels --
    see that function's docstring), so this just sums and divides by dt --
    no differencing or formation-step special-casing needed here. Both
    channels are included deliberately (see the module docstring's point
    3): Ashvini's main-progenitor-only tracking has nowhere else to credit
    the baryon budget that should accompany merger-driven dark matter mass
    growth, so excluding it from this rate isn't more physically correct,
    just a smaller number.
    """
    cosmic_time = time_at_z(redshifts)  # Gyr, same ordering as halo_masses
    dt = np.diff(cosmic_time)  # (n_steps,)
    rates = (smooth_accretion + merger_mass) / dt[None, :]
    rates = np.concatenate([rates, rates[:, -1:]], axis=1)  # pad to (N, n_steps+1)
    return rates


def _tree_generator(pymctrees_config_path, algorithm, z0, pk_kmax_override=None):
    """(tree generator, CosmoData, run_params, h) for a foraois config: the set-up shared by every live tree builder (it dominates the cost of a small build)."""
    cosmo_utils, PCHMergerTree, pymctrees_io = _import_pymctrees()
    if algorithm not in ("pch08", "zh"):
        raise ValueError(f"Unknown algorithm '{algorithm}' (expected 'pch08' or 'zh')")
    run_params = pymctrees_io.get_params(pymctrees_config_path)
    if pk_kmax_override is not None:
        run_params["Code"]["pk_kmax"] = float(pk_kmax_override)
    cosmo_data = cosmo_utils.CosmoData(run_params, redshift=[z0])
    if algorithm == "zh":
        from foraois import ZhangHuiMergerTree
        tree_generator = ZhangHuiMergerTree(cosmo_data, run_params, model=run_params["Code"].get("dm_model", "cdm"))
    else:
        tree_generator = PCHMergerTree(cosmo_data, run_params)
    return tree_generator, cosmo_data, run_params, run_params["Cosmology"]["h"]


def build_forest_masses(pymctrees_config_path, m0_msun, z0, z_max, dz, m_res_fraction=1e-4, batch_dex=0.1,
                        backend="numpy", seed=None, algorithm="zh", pk_kmax_override=None):
    """
    One tree per entry of `m0_msun` (final halo masses in Msun, any order), returned in the order given, in the same
    (halo_masses, halo_growth_rates, redshifts, merger_mass) contract as build_forest_live.

    The builders take one resolution M_res per call, so the trees are built in batches of `batch_dex` in log10 M0, each with
    M_res = m_res_fraction * (the largest M0 in the batch). The trees in a batch are therefore never finer than m_res_fraction * M0 (which
    the one-split-per-step condition at dz = 0.005 allows down to about 1e-4; docs/TREESAMPLE_AUDIT.md) and at most 10**batch_dex coarser.
    Each batch is seeded with seed + its index, so a rebuild with the same arguments is identical.
    """
    m0 = np.asarray(m0_msun, dtype=float)
    tree_generator, cosmo_data, run_params, h = _tree_generator(pymctrees_config_path, algorithm, z0, pk_kmax_override)
    group = np.floor((np.log10(m0) - np.log10(m0.min())) / batch_dex + 1e-9).astype(int)
    top = int(np.argmax(m0))
    _warn_if_timestep_noncompliant(tree_generator, cosmo_data, "pch08" if algorithm == "pch08" else "zh", m0[top] * h,
                                   m_res_fraction * m0[top] * h, z0, z_max, dz, model=run_params["Code"].get("dm_model", "cdm"))
    hm = hg = merger = z = None
    for k, g in enumerate(np.unique(group)):
        idx = np.flatnonzero(group == g)
        m_res = m_res_fraction * m0[idx].max()
        hm_g, z_g, smooth_g, merger_g = build_forest_for_bin(
            tree_generator, m0[idx], h, len(idx), z0, z_max, m_res, dz, backend, None if seed is None else seed + k)
        hg_g = compute_growth_rates(smooth_g, merger_g, z_g)
        if hm is None:
            z = z_g
            hm, hg = np.empty((len(m0), hm_g.shape[1])), np.empty((len(m0), hm_g.shape[1]))
            merger = np.empty((len(m0), merger_g.shape[1]))
        hm[idx], hg[idx], merger[idx] = hm_g, hg_g, merger_g
    return hm, hg, z, merger


def build_forest_live(pymctrees_config_path, mass_bin, n_halos, z0, z_max, dz,
                       m_res=None, backend="numpy", seed=None, algorithm="pch08", pk_kmax_override=None):
    """
    Generate a single mass bin's forest live via pymctrees, returned in
    Ashvini's own (halo_masses, halo_growth_rates, redshifts, merger_mass)
    contract -- a drop-in replacement for run()'s tree-loading call when
    basics.tree_source is 'pymctrees' instead of 'file' (the first three
    return values match the shapes/ordering ashvini.utils.read_trees()
    returns; merger_mass is new, not part of the file-based contract --
    see the module docstring).

    Builds a fresh CosmoData/PCHMergerTree from pymctrees_config_path on
    every call -- no caching, since tree generation is fast (seconds, not
    minutes, for the halo counts run() typically uses) and caching would add
    invalidation logic (config changed? seed changed?) for little benefit.
    If you want to reuse a generated forest across multiple runs, use the
    offline scripts/trees/build_trees_from_pymctrees.py + tree_source='file'
    instead.

    Parameters
    ----------
    pymctrees_config_path : str
        Path to a pymctrees YAML config (e.g. config/planck2018_camb.yml)
        -- cosmology, dm_model, window_function_type etc. all come from
        there, not from run_params.yaml.
    mass_bin : float
        Halo mass (Msun) at z0.
    n_halos : int
    z0, z_max, dz : float
    m_res : float or None
        Mass resolution (Msun); default 1e-3 * mass_bin.
    backend : {'numpy', 'numba'}
    seed : int or None
    algorithm : {'pch08', 'zh'}
        Tree generator. 'pch08' (default, unchanged) is PCHMergerTree; 'zh' is
        ZhangHuiMergerTree with the collapse barrier model taken from the
        config's dm_model. PCH08 main progenitors at small m_res/mass_bin are
        near-deterministic and assemble earlier than Zhang-Hui when dz violates the single-split-per-step requirement
        (N_upper >~ 0.1; foraois docs/PCH08_HIGH_Z_DIAGNOSTIC.md). A warning is issued when the maximum
        N_upper (PCH08) or EPS expected splits per step (Zhang-Hui) exceeds 0.1.
    pk_kmax_override : float or None
        If given, replaces the config file's own `Code.pk_kmax` in memory before building CosmoData
        (the file on disk is untouched). foraois's sigma(M)/alpha(M) are P(k) integrals truncated at
        pk_kmax and become inaccurate below a mass set by it (foraois docs/MODELS.md's "Numerical
        validity of sigma(M) and alpha(M) at low mass"; foraois.cosmo_utils.CosmoData.check_M_res warns
        when m_res is too small for the config's own pk_kmax). Use this rather than editing a shared
        config file when only one call site needs a larger pk_kmax than that config's other, documented
        uses require -- e.g. an SHMR scan reaching m_res ~ 1e4 Msun with a config otherwise used, and
        validated, only at m_res >~ 1e9 Msun.

    Returns
    -------
    halo_masses : np.ndarray, shape (n_halos, n_steps+1), Msun
    halo_growth_rates : np.ndarray, shape (n_halos, n_steps+1), Msun/Gyr
        Total growth rate (smooth accretion + merger-driven mass growth) --
        see compute_growth_rates' docstring for why merger_mass is included
        rather than excluded.
    redshifts : np.ndarray, shape (n_steps+1,)
    merger_mass : np.ndarray, shape (n_halos, n_steps), Msun
        Per-halo, per-step mass gained via a resolved merger; 0 except at
        an actual merger step. Already folded into halo_growth_rates above
        -- returned separately too as the discrete-event record, for any
        future merger-triggered physics. One entry per *gap* between
        consecutive halo_masses columns (n_steps, not n_steps+1).
    """
    tree_generator, cosmo_data, run_params, h = _tree_generator(pymctrees_config_path, algorithm, z0, pk_kmax_override)
    m_res_msun = m_res if m_res is not None else 1e-3 * mass_bin
    _warn_if_timestep_noncompliant(
        tree_generator, cosmo_data, "pch08" if algorithm == "pch08" else "zh", mass_bin * h, m_res_msun * h, z0, z_max, dz,
        model=run_params["Code"].get("dm_model", "cdm"))

    halo_masses, redshifts, smooth_accretion, merger_mass = build_forest_for_bin(
        tree_generator, mass_bin, h, n_halos, z0, z_max, m_res_msun, dz, backend, seed,
    )
    halo_growth_rates = compute_growth_rates(smooth_accretion, merger_mass, redshifts)

    return halo_masses, halo_growth_rates, redshifts, merger_mass
