"""accretion.smoothing_t_dyn: the store the halo growth rate passes through (processes/accretion.py, components/inflow.py)."""
import numpy as np
import pytest

from ashvini import config, utils
from ashvini.components.inflow import smoothed_growth_rate
from ashvini.main import run1
from ashvini.processes.accretion import smoothed_rate
from ashvini.reference.solve_ivp import run1_scalar
from papers import published

Z = np.linspace(25.0, 5.0, 2001)
T = utils.time_at_z(Z)


def burst():
    rate = 1e7 * np.ones((2, len(Z)))
    rate[1, 1000:1010] = 1e9
    return rate


def test_with_a_fixed_timescale_a_steady_rate_is_unchanged_and_mass_is_conserved():
    tau = np.full(len(T), 0.05)
    rate = burst()
    out = smoothed_rate(rate, T, tau)
    assert np.allclose(out[0], rate[0])
    dt = np.append(np.diff(T), T[-1] - T[-2])
    held_extra = np.sum((rate[1] - out[1]) * dt)            # what is still in the store beyond the steady content
    assert 0 <= held_extra < 1e-3 * np.sum((rate[1] - rate[0]) * dt)


def test_nothing_arrives_early_and_a_burst_is_spread():
    rate = burst()
    out = smoothed_growth_rate(Z, rate)
    assert np.array_equal(out[1, :1000], out[0, :1000])       # the same as without the burst until it happens
    assert np.all(out[0] <= rate[0] * (1 + 1e-9))             # the store grows with the dynamical time, and holds that gas back
    assert np.all(out[0] > 0.9 * rate[0])
    assert out[1].max() < 0.5 * rate[1].max()
    assert out[1, 1100] > 2 * rate[1, 1100]


def test_zero_switches_it_off():
    cfg = config.override(**{"accretion.smoothing_t_dyn": 0.0})
    rate = burst()
    assert smoothed_growth_rate(Z, rate, cfg) is rate
    with pytest.raises(ValueError):
        config.override(**{"accretion.smoothing_t_dyn": -1.0})


def test_the_default_is_half_a_dynamical_time_and_published_runs_have_none():
    assert config.DEFAULT.accretion.smoothing_t_dyn == 0.5
    assert published.integrator(config.DEFAULT, "present").cfg.accretion.smoothing_t_dyn == 0.5
    assert published.integrator(config.DEFAULT, "as_published").cfg.accretion.smoothing_t_dyn == 0.0
    assert published.integrator(config.DEFAULT, "as_published").inflow.config.accretion.smoothing_t_dyn == 0.0


def test_vectorised_and_reference_integrators_smooth_alike():
    mass, rate = 1e9 * np.ones(len(Z)), burst()[1]
    fast, slow = run1(mass, rate, Z), run1_scalar(mass, rate, Z)
    assert np.allclose(fast["gas_mass"], slow["gas_mass"], rtol=2e-2)
    unsmoothed = run1(mass, rate, Z, config=config.override(**{"accretion.smoothing_t_dyn": 0.0}))
    assert not np.allclose(fast["gas_mass"], unsmoothed["gas_mass"], rtol=0.1)
