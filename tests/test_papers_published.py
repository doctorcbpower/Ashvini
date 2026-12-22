"""papers/published.py: the delay, the accretion rates and the integrator choice (no tree file needed)."""
import h5py
import numpy as np
import pytest

from ashvini import config, utils
from papers import published
from papers.menon2024 import published as published_2024


def test_step_count_delay_stretches_in_time_on_a_redshift_grid():
    z = np.linspace(25.0, 5.0, 3000)
    t = utils.time_at_z(z)
    delay = published.StepCountDelay(config.override(**{"sn.delay_time": 0.015}), t)
    lag = np.arange(len(t)) - delay.delay_idx
    used = delay.delay_idx >= 0
    assert len(set(lag[used])) == 1                                     # a fixed number of steps
    j = np.flatnonzero(used)
    elapsed = t[j] - t[delay.delay_idx[j]]
    assert elapsed[0] == pytest.approx(0.015, rel=0.05)
    assert elapsed[-1] > 10 * elapsed[0]


def test_rates_read_from_the_file_and_differenced_in_time(tmp_path):
    z = np.linspace(25.0, 5.0, 101)
    mass = 1e7 * np.exp(-0.8 * (z - 5.0)) * np.ones((2, 1))
    with h5py.File(tmp_path / "t.h5", "w") as f:
        f["redshifts"] = z
        f["05e06/halo_masses"], f["05e06/halo_growth_rates"] = mass, 0.8 * mass
    trees = published.Trees(tmp_path / "t.h5")
    assert np.array_equal(trees(5e6, "as_published")[1], 0.8 * mass)    # per unit redshift, as stored
    present = trees(5e6, "present")[1]
    assert np.allclose(present[:, :-1] * np.diff(trees.time), np.diff(mass, axis=1))


def test_unknown_model_is_refused():
    with pytest.raises(ValueError):
        published.integrator(config.DEFAULT, "something_else")


def test_2024_numerics_count_delay_steps_and_hold_instantaneous_feedback_at_the_halo_number():
    z = np.linspace(25.0, 5.0, 2001)
    assert published_2024.redshift_at(published_2024.cosmic_time(z)) == pytest.approx(z)
    mass = 1e7 * np.ones((2, len(z)))
    rate = 1e6 * np.ones_like(mass)
    inst = config.override(**{"sn.type": "instantaneous", "reion.UVB_enabled": False})
    gas, stars = published_2024.simulate(mass, rate, z, inst)
    assert gas[1] == pytest.approx(gas[0], rel=1e-2)        # halo 1 takes its rates from step 1, hardly different from step 0
    assert not np.allclose(gas, published_2024.simulate(mass, rate, z, inst, step_redshift=True)[0], rtol=0.2)
    delayed = config.override(**{"sn.type": "delayed", "reion.UVB_enabled": False, "sn.delay_time": 0.015})
    by_steps = published_2024.simulate(mass, rate, z, delayed)[0]
    assert not np.allclose(by_steps, published_2024.simulate(mass, rate, z, delayed, delay_in_time=True)[0], rtol=0.2)
    assert np.all(by_steps >= 0) and np.all(stars >= 0)
