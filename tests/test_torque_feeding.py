"""Tests of feeding='torque' in run_reservoir_v2 (Hopkins & Quataert 2011 torque inflow as used by Angles-Alcazar+2013, 2015, 2017)."""
import numpy as np
import pytest
from paper_drivers.hzbh import model as hzbh_model, critical_seed as hzbh_seed
from ashvini import cosmology as cosm

C = cosm.MENON_POWER_2024


def tq(M_gas, M_star, M_bh, R0_pc, eps_T=0.5, f_d=1.0, eps_rad=0.1):
    """Torque supply in Msun/Gyr for masses in Msun and R0 in pc (the process function itself is CGS)."""
    from ashvini.constants import Gyr_s, Msun_g, pc_cm
    from ashvini.processes.black_holes import torque_supply_rate
    m = lambda x: np.asarray(x, dtype=float) * Msun_g
    return torque_supply_rate(m(M_gas), m(M_star), m(M_bh), R0_pc * pc_cm, eps_T, f_d, eps_rad) * (Gyr_s / Msun_g)


def _run(n_sub=8, seed=1e5, **kw):
    z = cosm.uniform_time_grid(20.0, 5.0, 401, C)
    t = C.time_at_z(z)
    return hzbh_model.run(1e12 * (t / t[-1]) ** 3, z, seed, cosmology=C, f_deliv=0.1, n_sub=n_sub, **kw)


def test_default_feeding_is_unchanged():
    a, b = _run(), _run(feeding="eta")
    for key in ("stars_mass", "bh_mass"):
        np.testing.assert_array_equal(a[key], b[key])


def test_zero_normalisation_means_no_growth():
    o = _run(feeding="torque", eps_T=0.0)
    np.testing.assert_allclose(o["bh_mass"][0, -1], 1e5)


def test_growth_increases_with_normalisation_and_budget_holds():
    bh = []
    for e in (0.05, 0.5, 5.0):
        o = _run(feeding="torque", eps_T=e)
        assert np.all(o["budget_ratio"] <= 1.0 + 1e-9)
        assert abs(o["baryon_residual"][0]) < 1e-6
        bh.append(o["bh_mass"][0, -1])
    assert bh[0] <= bh[1] <= bh[2]


def test_rate_scales_linearly_with_normalisation_when_uncapped():
    # early, gas-rich, far below the Eddington cap: the first-step BH growth is proportional to eps_T
    lo = _run(feeding="torque", eps_T=0.05, n_sub=1)["A_bh"]
    hi = _run(feeding="torque", eps_T=0.10, n_sub=1)["A_bh"]
    j = np.argmax(lo[0] > 0)
    np.testing.assert_allclose(hi[0, j], 2.0 * lo[0, j], rtol=1e-9)


@pytest.mark.parametrize("mode", ["ignore", "lose", "return"])
def test_unretained_options_conserve_baryons(mode):
    o = _run(feeding="torque", eps_T=2.5, torque_unretained=mode, torque_retention=0.05)
    assert np.all(np.isfinite(o["bh_mass"]))
    assert abs(o["baryon_residual"][0]) < 1e-6


def test_losing_the_unretained_gas_lowers_nuclear_growth():
    # Less nuclear gas means less BH growth and less nuclear star formation. Total stellar mass can rise because the weaker
    # AGN wind then removes less gas from the galaxy reservoir, so only the nuclear quantities are tested.
    ign = _run(feeding="torque", eps_T=2.5)
    lose = _run(feeding="torque", eps_T=2.5, torque_unretained="lose", torque_retention=0.05)
    assert lose["bh_mass"][0, -1] <= ign["bh_mass"][0, -1] * (1.0 + 1e-9)
    assert lose["stars_nuc"][0, -1] <= ign["stars_nuc"][0, -1] * (1.0 + 1e-9)


def test_lower_disc_fraction_lowers_growth():
    hi = _run(feeding="torque", eps_T=2.5, torque_f_d=1.0)["bh_mass"][0, -1]
    lo = _run(feeding="torque", eps_T=2.5, torque_f_d=0.5)["bh_mass"][0, -1]
    assert lo <= hi


@pytest.mark.parametrize("kw", [dict(feeding="x"), dict(eps_T=-1.0), dict(torque_f_d=0.0), dict(torque_f_d=1.5),
                                dict(torque_unretained="x"), dict(torque_retention=0.0)])
def test_invalid_options_raise(kw):
    with pytest.raises(ValueError):
        _run(**kw)


def test_rate_formula_at_reference_values():
    # M_gas = M_star = 1e8, M_BH = 1e8, R0 = 100 pc, f_d = 1: (M_BH/1e8)^(1/6) = 1, (R0/100)^(-3/2) = 1, M_d/1e9 = 0.2, f_gas = 0.5
    f0 = 0.31 * 0.2 ** (-1.0 / 3.0)
    expected = 0.9 * 0.5 * 0.2 / (1.0 + f0 / 0.5) * 1e9
    np.testing.assert_allclose(tq(1e8, 1e8, 1e8, 100.0, eps_T=0.5, f_d=1.0, eps_rad=0.1), expected, rtol=1e-12)


def test_rate_scalings():
    base = tq(1e8, 1e8, 1e8, 100.0)
    np.testing.assert_allclose(tq(1e8, 1e8, 1e8, 100.0, eps_T=1.0), 2.0 * base, rtol=1e-12)      # linear in eps_T
    np.testing.assert_allclose(tq(1e8, 1e8, 64e8, 100.0), 2.0 * base, rtol=1e-12)                # M_BH^(1/6): 64^(1/6) = 2
    np.testing.assert_allclose(tq(1e8, 1e8, 1e8, 400.0), base / 8.0, rtol=1e-12)                 # R0^(-3/2)


def test_rate_vanishes_without_gas_or_bh():
    assert tq(0.0, 1e8, 1e8, 100.0) == 0.0
    assert tq(1e8, 1e8, 0.0, 100.0) == 0.0
    assert tq(0.0, 0.0, 1e8, 100.0) == 0.0


def test_rate_is_vectorised_and_falls_with_disc_fraction():
    r = tq(np.array([1e9, 1e9]), np.array([0.0, 0.0]), np.array([1e8, 1e8]), 100.0, f_d=1.0)
    assert r.shape == (2,) and np.all(r > 0)
    assert tq(1e9, 1e8, 1e8, 100.0, f_d=0.5) < tq(1e9, 1e8, 1e8, 100.0, f_d=1.0)
