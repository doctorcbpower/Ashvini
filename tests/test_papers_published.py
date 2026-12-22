"""papers/published.py: the delay, the accretion rates and the integrator choice (no tree file needed)."""
import h5py
import numpy as np
import pytest

from ashvini import config, utils
from papers import published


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
