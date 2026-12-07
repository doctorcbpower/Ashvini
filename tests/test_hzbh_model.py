"""
Tests of the paper driver's model (paper_drivers/hzbh/model.py): the baryons are conserved in every configuration, the
parameter dictionary refuses what makes no sense, and the legacy switches still give the frozen model
(tests/test_reservoir_stock_v2.py compares the two in detail).
"""
import numpy as np
import pytest

from ashvini import utils
from ashvini.cosmology import MENON_POWER_2024, interpolate_tree_onto_grid, uniform_time_grid
from paper_drivers.hzbh import model

FIXTURE = "tests/fixtures/merger_trees_fixture.h5"

CONFIGS = {
    "revised_default": {},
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
