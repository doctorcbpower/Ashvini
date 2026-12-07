"""Tests of the AGN wind options of run_reservoir_v2: momentum-driven (default), energy-driven, and off (f_mom = 0)."""
import numpy as np
import pytest
from paper_drivers.hzbh import model as hzbh_model, critical_seed as hzbh_seed
from ashvini import cosmology as cosm

C = cosm.MENON_POWER_2024


def _run(**kw):
    z = cosm.uniform_time_grid(20.0, 5.0, 401, C)
    t = C.time_at_z(z)
    return hzbh_model.run(1e12 * (t / t[-1]) ** 3, z, 1e5, cosmology=C, f_deliv=0.1, n_sub=8, **kw)


def test_momentum_is_the_default():
    a, b = _run(), _run(agn_wind="momentum")
    for key in ("stars_mass", "bh_mass"):
        np.testing.assert_array_equal(a[key], b[key])


def test_black_hole_growth_orders_with_wind_strength():
    # No AGN wind lets the black hole grow most, the energy-driven wind (loading larger by ~2 eps_w c / sigma) least.
    off = _run(f_mom=0.0)["bh_mass"][0, -1]
    mom = _run()["bh_mass"][0, -1]
    en = _run(agn_wind="energy")["bh_mass"][0, -1]
    assert off >= mom >= en


def test_baryon_budget_holds_for_energy_wind():
    o = _run(agn_wind="energy")
    assert np.all(o["budget_ratio"] <= 1.0 + 1e-9)
    assert np.all(np.isfinite(o["bh_mass"]))


def test_stronger_coupling_lowers_growth():
    lo, hi = _run(agn_wind="energy", eps_w=0.005)["bh_mass"][0, -1], _run(agn_wind="energy", eps_w=0.05)["bh_mass"][0, -1]
    assert lo >= hi


@pytest.mark.parametrize("kw", [dict(agn_wind="thermal"), dict(eps_w=0.0), dict(eps_w=1.5)])
def test_invalid_options_raise(kw):
    with pytest.raises(ValueError):
        _run(**kw)
