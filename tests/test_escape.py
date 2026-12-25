"""Escape of supernova energy through low-column channels (processes/escape.py, components/escape.py)."""
import numpy as np
import pytest

from ashvini import utils
from ashvini.components.escape import EscapeDiagnostic
from ashvini.config import DEFAULT
from ashvini.constants import Msun_g, kpc_cm, m_H, pc_cm
from ashvini.integrators.grid import GridIntegrator
from ashvini.processes import escape


def test_escape_fraction_matches_a_sampled_lognormal_of_the_given_mean():
    mean, width, critical = 3.0e21, 1.2, 4.0e20
    draws = np.random.default_rng(1).lognormal(np.log(mean) - 0.5 * width ** 2, width, 2_000_000)
    assert draws.mean() == pytest.approx(mean, rel=1e-2)
    assert float(escape.escape_fraction(critical, mean, width)) == pytest.approx(np.mean(draws < critical), abs=1e-3)
    assert float(escape.escape_fraction(0.0, mean, width)) == 0.0
    assert float(escape.escape_fraction(critical, 0.0, width)) == 0.0


def test_critical_column_and_width():
    assert float(escape.critical_column(1.0)) == pytest.approx(22.6 * pc_cm)
    assert float(escape.critical_column(100.0)) == pytest.approx(22.6 * pc_cm * 100.0 ** 0.58)
    assert float(escape.cooling_radius_cm(1.0, 0.0)) == float(escape.cooling_radius_cm(1.0, 0.01))
    s = escape.column_width(np.array([0.5, 1.0, 5.0, 20.0]))
    assert np.all(np.diff(s) > 0)
    assert float(escape.column_width(5.0)) == pytest.approx(np.sqrt(np.log(1.0 + 0.1 * 6.25)))


def test_disc_gas_state_holds_half_the_mass():
    M, R = 1e8 * Msun_g, 1.0 * kpc_cm
    H, N, n = escape.disc_gas_state(M, R, 40e5, 10e5)
    assert float(H) == pytest.approx(0.25 * R)
    assert float(N * 2 * m_H / escape.X_HYDROGEN * 2 * np.pi * R ** 2) == pytest.approx(M)
    assert float(n * H) == pytest.approx(float(N))
    assert float(escape.disc_gas_state(M, R, 5e5, 10e5)[0]) == R          # never thicker than it is wide


def test_diagnostic_leaves_the_model_unchanged():
    z = np.linspace(20.0, 6.0, 200)
    M = np.exp(np.linspace(np.log(2e7), np.log(3e10), len(z)))[None, :] * np.array([[1.0], [0.1]])
    M[1, :20] = 0.0                                                      # not yet formed
    rate = np.maximum(np.gradient(M, utils.time_at_z(z), axis=1), 0.0)
    plain, _ = GridIntegrator(DEFAULT).run(M, rate, z)
    diag = EscapeDiagnostic(DEFAULT)
    watched = GridIntegrator(DEFAULT)
    watched.edit_chain = lambda chain: chain.insert_before("gas_and_stars", diag)
    state, _ = watched.run(M, rate, z)
    for name in ("gas_mass", "stars_mass", "gas_metals", "stars_metals", "dust_mass", "bh_mass"):
        np.testing.assert_array_equal(getattr(state, name), getattr(plain, name))
    for r in diag.record.values():
        for value in r.values():
            assert np.all(np.isfinite(value))
        assert np.all((r["f_esc"] >= 0) & (r["f_esc"] <= 1))
