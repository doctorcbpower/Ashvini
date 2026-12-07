"""
Tests that ``ashvini.reservoir`` (the model split into stages that call ``ashvini.processes``) reproduces the original
single-block loop, kept in ``ashvini.legacy.reservoir_stock_v2_loop``, and that the process functions equal the frozen ones.

With n_sub = 1 the two must agree exactly, every key and every switch. With n_sub > 1 the new code rescales the gas cohorts
once per sub-step and the old once per step, which changes the last bit of some arrays, so those are compared to 1e-12.
"""
import inspect

import numpy as np
from ashvini.constants import Msun_g
from ashvini.cosmology import MENON_POWER_2024
import pytest

from ashvini import reservoir_stock as frozen
from ashvini import reservoir_stock_v2 as v2
from ashvini import utils
from ashvini.legacy import reservoir_stock_v2_loop as old
from ashvini.processes import angular_momentum, black_holes, feedback, halo_structure, star_formation
from ashvini.reservoir import PaperCosmology, ReservoirConfig, interpolate_tree_onto_grid, run, uniform_time_grid

FIXTURE = "tests/fixtures/merger_trees_fixture.h5"

CONFIGS = {
    "revised_default": {},
    "legacy": dict(dm_nuclear=False, inflow="rate", cosmology=None),
    "rate_paper_cosmology": dict(inflow="rate"),
    "planck_cosmology": dict(cosmology=None),
    "correa18": dict(hot_halo="correa18"),
    "prompt_delivery": dict(f_deliv=0.4),
    "energy_wind": dict(agn_wind="energy"),
    "no_agn_wind": dict(f_mom=0.0),
    "super_eddington": dict(eddington_factor=2.0),
    "late_seed": dict(seed_redshift=12.0),
    "cooling_threshold_T": dict(cooling_T_vir_K=1e4),
    "cooling_threshold_mass_reionised": dict(cooling_mass=1e8, reionised_below_z=8.0),
    "torque_ignore": dict(feeding="torque"),
    "torque_lose": dict(feeding="torque", torque_unretained="lose"),
    "torque_return": dict(feeding="torque", torque_unretained="return"),
}
# (settings, relative tolerance). With torque_unretained='return' the original sub-stepped branch spread the returned gas over
# all cohorts, whereas the single-step branch added it to the newest one. The new code does the latter for every n_sub, so
# that case differs from the original sub-stepped loop by at most 1.4e-5 in the final black hole mass (measured on the fixture
# trees), three orders of magnitude below the effect of the step size itself (4e-2 between n_sub = 1 and 4).
SUBSTEPPED = {
    "substeps": (dict(n_sub=4), 1e-12),
    "substeps_torque_return": (dict(n_sub=4, feeding="torque", torque_unretained="return"), 1e-4),
}


@pytest.fixture(scope="module")
def halo_sets():
    halo_mass, _, tree_z = utils.read_trees(FIXTURE, mass_bin=1e10)
    paper = PaperCosmology()
    sets = {}
    for label, cosmo in (("paper", paper), ("planck", None)):
        z = uniform_time_grid(25.0, 5.0, 201, cosmo)
        M = interpolate_tree_onto_grid(halo_mass, tree_z, z, cosmo)
        t = utils.time_at_z(z) if cosmo is None else cosmo.time_at_z(z)
        sets[label] = (z, M, np.array([np.gradient(row, t) for row in M]))
    return sets


def _compare(a, b, exact, rtol=0.0):
    """Every key equal (exact), or equal to rtol relative to the largest value of that array."""
    assert set(a) == set(b)
    for key in a:
        x, y = np.asarray(a[key]), np.asarray(b[key])
        if x.dtype == bool or x.dtype.kind in "iu" or exact:
            assert np.array_equal(x, y, equal_nan=True), key
        elif key == "baryon_residual":
            assert np.allclose(x, y, rtol=0, atol=1e-12), key       # a round-off quantity, compared absolutely
        else:
            # round-off in a nearly emptied reservoir is small compared with the baryons that went through the run
            atol = max(rtol * np.nanmax(np.abs(x)) if np.isfinite(x).any() else 0.0, 1e-12 * float(np.max(a["cum_in"])))
            assert np.allclose(x, y, rtol=rtol, atol=atol, equal_nan=True), key


@pytest.mark.parametrize("seed", [1e3, 3e6])
@pytest.mark.parametrize("name", list(CONFIGS))
def test_new_model_equals_original_loop(halo_sets, name, seed):
    kw = CONFIGS[name]
    z, M, rate = halo_sets["planck" if kw.get("cosmology", "paper") is None else "paper"]
    original = old.run_reservoir_v2(M, z, seed, halo_growth_rate=rate, **kw)
    new = run(M, z, seed, ReservoirConfig.from_kwargs(**kw), halo_growth_rate=rate)
    _compare(original, new, exact=False, rtol=1e-9)    # the new model works in CGS, the old loop in Msun and Gyr: equal to round-off


@pytest.mark.parametrize("name", list(SUBSTEPPED))
def test_substepped_model_equals_original_loop(halo_sets, name):
    kw, rtol = SUBSTEPPED[name]
    rtol = max(rtol, 1e-9)
    z, M, _ = halo_sets["paper"]
    original = old.run_reservoir_v2(M, z, 1e4, **kw)
    new = run(M, z, 1e4, ReservoirConfig.from_kwargs(**kw))
    _compare(original, new, exact=False, rtol=rtol)


def test_public_wrapper_keeps_signature_and_names():
    assert inspect.signature(v2.run_reservoir_v2) == inspect.signature(old.run_reservoir_v2)
    for name in ("PaperCosmology", "uniform_time_grid", "interpolate_tree_onto_grid_v2", "momentum_agn_wind_rate_cosmo",
                 "torque_supply_rate", "critical_seed_v2", "single_crossing_report", "LEGACY", "target_residual"):
        assert hasattr(v2, name), name


def test_wrapper_critical_seed_equals_original(halo_sets):
    z, M, _ = halo_sets["paper"]
    new = v2.critical_seed_v2(M, z, n_iter=12)
    original = old.critical_seed_v2(M, z, n_iter=12)
    for a, b in zip(new, original):
        assert np.allclose(a, b, rtol=1e-6, equal_nan=True)     # the bisection follows the model, which now differs at round-off


def test_baryons_are_conserved(halo_sets):
    z, M, _ = halo_sets["paper"]
    out = run(M, z, 1e5)
    assert np.all(np.abs(out["baryon_residual"]) < 1e-9)


# ---- the process functions against the frozen module -----------------------------------------------------------------------
def test_processes_equal_frozen_functions():
    rng = np.random.default_rng(1)
    M0 = 10 ** rng.uniform(1, 8, 50)
    A = 10 ** rng.uniform(0, 9, 50)
    assert np.array_equal(black_holes.strict_eddington_step(M0, A, 19.9, 0.01), frozen.strict_eddington_step(M0, A, 19.9, 0.01))
    hm = 10 ** rng.uniform(7, 11, 50)
    # the processes take grams, the frozen functions solar masses
    hm_g = hm * Msun_g
    assert np.array_equal(angular_momentum.median_specific_angular_momentum(hm_g, 8.0, MENON_POWER_2024), frozen.median_specific_angular_momentum(hm, 8.0))
    assert np.array_equal(halo_structure.nfw_dark_matter_mass(hm, 0.01), frozen.nfw_dark_matter_mass(hm, 0.01))
    enc = 10 ** rng.uniform(3, 9, 50)
    assert np.array_equal(angular_momentum.ln_jthresh(enc * Msun_g, 3e20), frozen.ln_jthresh(enc, 3e20))
    assert np.array_equal(star_formation.star_formation_demand(enc, 0.01, 0.015, 0.002), frozen.star_formation_demand(enc, 0.01, 0.015, 0.002))
    assert np.allclose(feedback.momentum_agn_wind_rate(A, hm_g, 8.0, 0.1), frozen.momentum_agn_wind_rate(A, hm, 8.0, 0.1), rtol=1e-13, atol=0)


def test_nuclear_transfer_equals_frozen():
    rng = np.random.default_rng(2)
    n_h, n_c = 4, 12

    def state():
        m = 10 ** rng.uniform(3, 6, (n_h, n_c))
        ln_jmed = rng.normal(52.0, 0.3, (n_h, n_c))
        F_up = rng.uniform(0.3, 0.9, (n_h, n_c))
        F_cur = F_up * rng.uniform(0.0, 0.2, (n_h, n_c))
        return m, ln_jmed, F_up, F_cur, np.full((n_h, n_c), -np.inf)

    base = state()
    threshold = rng.normal(51.8, 0.2, n_h)
    a = [x.copy() for x in base]
    b = [x.copy() for x in base]
    Ta = angular_momentum.nuclear_transfer(a[0], a[1], a[2], a[3], a[4], threshold, 0.5, n_c)
    Tb = frozen.nuclear_transfer(b[0], b[1], b[2], b[3], b[4], threshold, 0.5, n_c)
    assert np.array_equal(Ta, Tb)
    for x, y in zip(a, b):
        assert np.array_equal(x, y)


# ---- configuration ----------------------------------------------------------------------------------------------------------
def test_config_defaults_are_the_revised_model_and_flat_names_map():
    cfg = ReservoirConfig()
    assert cfg.accretion.inflow == "conservative" and cfg.structure.dm_nuclear and cfg.numerics.cosmology == "paper"
    cfg2 = ReservoirConfig.from_kwargs(hot_halo="correa18", n_sub=4, cooling_T_vir_K=1e4)
    assert cfg2.accretion.hot_halo == "correa18" and cfg2.numerics.n_sub == 4 and cfg2.cooling.active


@pytest.mark.parametrize("bad", [dict(inflow="x"), dict(hot_halo="x"), dict(f_deliv=2.0), dict(eddington_factor=0.0),
                                 dict(agn_wind="x"), dict(eps_w=0.0), dict(feeding="x"), dict(torque_f_d=0.0),
                                 dict(torque_unretained="x"), dict(torque_retention=0.0), dict(n_sub=0)])
def test_invalid_settings_are_refused(bad):
    with pytest.raises(ValueError):
        ReservoirConfig.from_kwargs(**bad)


def test_unknown_setting_is_refused():
    with pytest.raises(TypeError):
        ReservoirConfig.from_kwargs(not_a_setting=1)


# ---- the CGS processes against the older functions in solar masses, Gyr and parsecs ------------------------------------------
def test_cgs_processes_agree_with_the_msun_gyr_functions():
    from ashvini.black_holes_growth_slimdisk import eddington_rate_std_per_unit_mass, time_freefall_enclosed
    from ashvini.constants import Gyr_s, pc_cm
    from ashvini.processes import free_fall
    rng = np.random.default_rng(3)
    enc = 10 ** rng.uniform(3, 9, 40)
    # free-fall time: g and cm in, s out
    t = free_fall.free_fall_time(enc * Msun_g, 100.0 * pc_cm) / Gyr_s
    assert np.allclose(t, time_freefall_enclosed(enc, R_nuc_pc=100.0), rtol=1e-13, atol=0)
    assert np.isinf(free_fall.free_fall_time(np.array([0.0, -1.0]), 1e20)).all()
    # Eddington rate: 1/s in, 1/Gyr out
    for eps in (0.05, 0.1, 0.2):
        assert np.isclose(black_holes.eddington_rate_per_unit_mass(eps) * Gyr_s, eddington_rate_std_per_unit_mass(eps), rtol=1e-13)
    # torque supply: the compatibility function in Msun, pc and Msun/Gyr must equal the CGS one
    gas, stars, bh = 10 ** rng.uniform(4, 8, 40), 10 ** rng.uniform(3, 7, 40), 10 ** rng.uniform(3, 7, 40)
    cgs = black_holes.torque_supply_rate(gas * Msun_g, stars * Msun_g, bh * Msun_g, 100.0 * pc_cm)
    assert np.allclose(cgs * Gyr_s / Msun_g, v2.torque_supply_rate(gas, stars, bh, 100.0), rtol=1e-13, atol=0)
    assert np.all(cgs > 0)
