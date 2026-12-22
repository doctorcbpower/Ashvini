"""
Tests of the paper driver's model (ashvini/models/nuclear_reservoir.py): the baryons are conserved in every configuration, the
parameter dictionary refuses what makes no sense, and the legacy switches still give the frozen model
(tests/test_reservoir_stock_v2.py compares the two in detail).
"""
import numpy as np
import pytest

from ashvini import utils
from ashvini.cosmology import MENON_POWER_2024, interpolate_tree_onto_grid, uniform_time_grid
from ashvini.models import nuclear_reservoir as model

FIXTURE = "tests/fixtures/merger_trees_fixture.h5"

CONFIGS = {
    "revised_default": {},
    "correa18": dict(hot_halo="correa18"),
    "prompt_delivery": dict(f_deliv=0.4),
    "energy_wind": dict(agn_wind="energy"),
    "no_agn_wind": dict(f_mom=0.0),
    "super_eddington": dict(eddington_factor=2.0),
    "late_seed": dict(seed_trigger="redshift", seed_redshift=12.0),
    "seed_at_start": dict(seed_trigger="start"),
    "cooling_threshold_T": dict(cooling_T_vir_K=1e4),
    "cooling_threshold_mass_reionised": dict(cooling_mass=1e8, reionised_below_z=8.0),
    "torque_ignore": dict(feeding="torque"),
    "torque_lose": dict(feeding="torque", torque_unretained="lose"),
    "torque_return": dict(feeding="torque", torque_unretained="return"),
    "substeps": dict(n_sub=4),
}


@pytest.fixture(scope="module")
def halos():
    halo_mass, _, tree_z = utils.read_trees(FIXTURE, mass_bin=1e10)
    z = uniform_time_grid(25.0, 5.0, 201, MENON_POWER_2024)
    return z, interpolate_tree_onto_grid(halo_mass, tree_z, z, MENON_POWER_2024)


@pytest.mark.parametrize("name", list(CONFIGS))
def test_baryons_are_conserved(halos, name):
    z, M = halos
    out = model.run(M, z, 1e4, **CONFIGS[name])
    assert np.all(np.abs(out["baryon_residual"]) < 1e-9)
    assert np.all(out["budget_ratio"] <= 1.0 + 1e-9)


def test_defaults_are_the_revised_model():
    p = model.PARAMETERS
    assert p["inflow"] == "conservative" and p["dm_nuclear"] and p["cosmology"] == "menon_power_2024"


@pytest.mark.parametrize("bad", [dict(inflow="x"), dict(hot_halo="x"), dict(f_deliv=2.0), dict(eddington_factor=0.0),
                                 dict(agn_wind="x"), dict(eps_w=0.0), dict(feeding="x"), dict(torque_f_d=0.0),
                                 dict(torque_unretained="x"), dict(torque_retention=0.0), dict(n_sub=0)])
def test_invalid_settings_are_refused(halos, bad):
    z, M = halos
    with pytest.raises(ValueError):
        model.run(M[:1], z, 1e4, **bad)


def test_unknown_setting_is_refused(halos):
    z, M = halos
    with pytest.raises(TypeError):
        model.run(M[:1], z, 1e4, not_a_setting=1)


def test_rate_inflow_needs_a_rate(halos):
    z, M = halos
    with pytest.raises(ValueError):
        model.run(M[:1], z, 1e4, inflow="rate")


# ---- the hot halo reservoir -------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def massive_halo():
    z = uniform_time_grid(25.0, 5.0, 301, MENON_POWER_2024)
    t = MENON_POWER_2024.time_at_z(z)
    return z, (3e12 * (t / t[-1]) ** 6)[None, :]


@pytest.mark.parametrize("mode", ["fraction", "cooling_time"])
@pytest.mark.parametrize("n_sub", [1, 4])
def test_hot_reservoir_conserves_baryons_and_stores_gas(massive_halo, mode, n_sub):
    z, M = massive_halo
    out = model.run(M, z, 1e5, hot_reservoir=mode, n_sub=n_sub)
    assert np.all(np.abs(out["baryon_residual"]) < 1e-9)
    assert np.all(out["gas_hot"] >= 0.0)
    assert out["gas_hot"].max() > 0.0 and out["mdot_cool"].max() > 0.0


def test_hot_reservoir_off_stores_nothing(massive_halo):
    z, M = massive_halo
    out = model.run(M, z, 1e5)
    assert np.all(out["gas_hot"] == 0.0) and np.all(out["mdot_cool"] == 0.0)


def test_slow_cooling_holds_more_gas_in_the_hot_halo(massive_halo):
    z, M = massive_halo
    quick = model.run(M, z, 1e5, hot_reservoir="fraction", eta_cool=10.0)
    slow = model.run(M, z, 1e5, hot_reservoir="fraction", eta_cool=0.1)
    assert slow["gas_hot"][0, -1] > quick["gas_hot"][0, -1]
    assert slow["stars_mass"][0, -1] < quick["stars_mass"][0, -1]


def test_cooling_time_scales_as_expected():
    from ashvini.constants import Msun_g
    from ashvini.processes import cooling, halo_structure
    R, V = halo_structure.virial_radius_velocity(1e11 * Msun_g, 6.0, MENON_POWER_2024)
    t1 = cooling.hot_gas_cooling_time(1e9 * Msun_g, R, V)
    t2 = cooling.hot_gas_cooling_time(2e9 * Msun_g, R, V)
    assert np.isclose(t1 / t2, 2.0, rtol=1e-12)            # t_cool is inversely proportional to the density
    assert np.isinf(cooling.hot_gas_cooling_time(0.0, R, V))
    assert np.all(cooling.cooled_mass(1.0, 1e-30, 1e9) <= 1.0) and cooling.cooled_mass(1.0, np.inf, 1.0) == 0.0


def test_hot_reservoir_needs_the_step_cold_fraction(halos):
    z, M = halos
    with pytest.raises(ValueError):
        model.run(M[:1], z, 1e4, hot_reservoir="fraction", hot_halo="correa18")


# ---- when the seed is planted ------------------------------------------------------------------------------------------------
def test_default_seed_is_planted_after_the_first_nuclear_stars(halos):
    z, M = halos
    out = model.run(M, z, 1e5)
    assert np.all(out["bh_mass"][:, 0] == 0.0)                       # no black hole at the first node
    first = np.argmax(out["stars_nuc"] > 0.0, axis=1)                  # first node with nuclear stars
    planted = np.argmax(out["bh_mass"] > 0.0, axis=1)
    assert np.all(planted == first)                                    # the seed appears at the start of the next step's state
    assert np.allclose(out["z_seed_planted"], z[first])
    assert np.allclose(out["bh_mass"][np.arange(len(first)), planted], 1e5, rtol=1e-12)


def test_seed_at_start_puts_the_black_hole_in_the_first_node(halos):
    z, M = halos
    out = model.run(M, z, 1e5, seed_trigger="start")
    assert np.allclose(out["bh_mass"][:, 0], 1e5, rtol=1e-12) and np.all(out["z_seed_planted"] == z[0])


def test_redshift_trigger_needs_a_redshift(halos):
    z, M = halos
    with pytest.raises(ValueError):
        model.run(M[:1], z, 1e5, seed_trigger="redshift")
