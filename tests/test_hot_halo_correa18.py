"""Tests of the Correa et al. (2018) hot-halo suppression option (ashvini/processes/hot_halo_correa18.py and run_reservoir_v2(hot_halo=...))."""
import numpy as np
import pytest
from ashvini.models import nuclear_reservoir
from ashvini import cosmology as cosm
from ashvini.processes.hot_halo_correa18 import f_cold_waterval25, f_acc_hot, f_hot_gas, hot_gas_slope, cooling_radius_ratio, zeta_correa18
from ashvini.constants import Msun_g
from ashvini.processes.halo_structure import virial_radius_velocity

C = cosm.MENON_POWER_2024


def test_hot_fraction_values():
    assert f_acc_hot(1e12 * 10 ** -0.15) == pytest.approx(0.5)             # eq. 10 midpoint
    assert f_acc_hot(1e12) == pytest.approx(1 / (np.exp(-4.3 * 0.15) + 1))
    assert f_hot_gas(1e12) == pytest.approx(10 ** -0.8)                      # eq. 18 at x = 0
    # the redshift shift reproduces the quoted 0.5 (z = 1) and 0.2 (z = 2) at 1e12 Msun to within a few hundredths
    assert f_acc_hot(1e12, 1.0, 0.235) == pytest.approx(0.5, abs=0.1)
    assert f_acc_hot(1e12, 2.0, 0.235) == pytest.approx(0.2, abs=0.05)


def test_slope_values_and_bounds():
    assert hot_gas_slope(10 ** 12.7) == pytest.approx(-0.86)
    assert hot_gas_slope(1e10) == pytest.approx(-2.0)


def test_no_heating_means_no_suppression_from_cooling():
    R, V = virial_radius_velocity(np.array([1e12]) * Msun_g, 2.0, C)
    assert cooling_radius_ratio(1e12, 0.0, R, V)[0] == pytest.approx(1.0)


def test_cooling_radius_decreases_with_heating_and_zeta_bounded():
    M = np.full(5, 3e12)
    R, V = virial_radius_velocity(M * Msun_g, 3.0, C)
    s = cooling_radius_ratio(M, np.array([1e9, 1e10, 1e11, 1e12, 1e13]), R, V)
    assert np.all(np.diff(s) <= 1e-12)
    zeta = zeta_correa18(M, np.array([1e9, 1e10, 1e11, 1e12, 1e13]), R, V, z=3.0)
    assert np.all((zeta > 0) & (zeta <= 1.0))
    assert np.all(zeta >= 1 - f_acc_hot(M, 3.0) - 1e-12)


def _tree(M0=1e12, n=401):
    z = cosm.uniform_time_grid(20.0, 5.0, n, C)
    t = C.time_at_z(z)
    return z, M0 * (t / t[-1]) ** 3


def test_step_option_is_default_and_unchanged():
    z, m = _tree()
    a = nuclear_reservoir.run(m, z, 1e4, cosmology=C)
    b = nuclear_reservoir.run(m, z, 1e4, cosmology=C, hot_halo="step")
    np.testing.assert_array_equal(a["stars_mass"], b["stars_mass"])


def test_correa18_runs_and_conserves_budget():
    z, m = _tree()
    o = nuclear_reservoir.run(m, z, 1e4, cosmology=C, hot_halo="correa18")
    assert np.all(np.isfinite(o["stars_mass"])) and o["stars_mass"][0, -1] > 0
    assert np.all(o["budget_ratio"] <= 1.0 + 1e-9)
    # the suppression can only remove inflow relative to no hot-halo suppression at all
    o_none = nuclear_reservoir.run(m, z, 1e4, cosmology=C, hot_halo="step", M_hot=1e20)
    assert o["cum_in"][0] <= o_none["cum_in"][0] * (1 + 1e-9)


def test_invalid_option_raises():
    z, m = _tree()
    with pytest.raises(ValueError):
        nuclear_reservoir.run(m, z, 1e4, cosmology=C, hot_halo="nonsense")


def test_waterval25_cold_fraction():
    assert f_cold_waterval25(1e12, 0.0) == pytest.approx(0.352, abs=0.01)             # S1 at z = 0
    assert f_cold_waterval25(1e12, 5.0) == pytest.approx(0.595, abs=0.01)             # S2 at z = 5
    assert f_cold_waterval25(3e12, 5.0) == pytest.approx(0.42, abs=0.01)
    M = np.logspace(10.5, 13.5, 30)
    for z in (0.0, 2.0, 5.0):
        assert np.all(np.diff(f_cold_waterval25(M, z)) < 0)                           # cold fraction falls with mass
    assert f_acc_hot(3e12, 5.0, model="waterval25") == pytest.approx(1 - f_cold_waterval25(3e12, 5.0))
    with pytest.raises(ValueError):
        f_acc_hot(1e12, model="nonsense")
