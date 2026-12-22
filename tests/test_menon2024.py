"""The tree histories and UV inflow of papers/menon2024 (no foraois needed: the raw trees are made up)."""
import numpy as np
import pytest

from ashvini import config, utils
from papers.menon2024 import run, trees


@pytest.fixture
def made_up_trees(monkeypatch):
    z = np.linspace(25.0, 5.0, 201)                               # time order, as the tree builder returns it
    mass = 1e8 * np.exp(-0.8 * (z - 5.0)) * np.ones((2, 1))
    mass[1, z > 15.0] = 0.0                                        # second halo unresolved before z = 15
    monkeypatch.setattr(trees, "raw_trees", lambda M0, settings: (mass, z))
    return {"n_nodes_log_a": 50, "z0": 5.0, "z_max": 25.0}


def test_histories_and_the_two_rates(made_up_trees):
    mass, per_time, z = trees.histories(1e8, made_up_trees, 500)
    _, per_z, _ = trees.histories(1e8, made_up_trees, 500, rate_is="per_redshift")
    assert np.allclose(mass[:, -1], 1e8)
    assert np.all(np.diff(mass, axis=1) >= 0)
    assert mass[1, 0] == 0 and per_time[1, 0] == 0
    born = np.flatnonzero(mass[1] > 0)[0]
    assert per_time[1, born - 1] == 0                              # no spike as it appears
    dt, dz = np.diff(utils.time_at_z(z)), -np.diff(z)
    assert np.allclose(per_z[0, :-1] * dz, per_time[0, :-1] * dt)


def test_published_inflow_uses_hubble_in_km_per_s_per_mpc():
    cfg = config.override(**{"reion.z_reion": 7.0})
    rate = run.PublishedUVInflow(cfg).rate(6.0, 1e8, 1e9)
    h = utils.hubble_rate_per_s(6.0) * run.Mpc_cm / 1e5
    assert 500 < h < 900                                            # H(z=6) in km/s/Mpc, not 1/Gyr
    s = run.reionization.uv_suppression_rate_dependent(6.0, 1e8, 1e9, lambda z: utils.hubble_rate_per_s(z) * run.Mpc_cm / 1e5,
                                                       cfg.reion.z_reion, cfg.reion.gamma, cfg.reion.omega)
    assert rate == pytest.approx(utils.Omega_b / utils.Omega_m * 1e9 * s)


def test_unknown_model_is_refused():
    with pytest.raises(ValueError):
        run.simulate(None, None, None, None, model="per_gyr")
