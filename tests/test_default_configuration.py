"""run_params.yaml is the study baseline; the older values are applied by presets.use_legacy_defaults for what was made with them."""
import numpy as np
import pytest

from ashvini import config, utils
from ashvini.interface import presets
from ashvini.main import run_events, run_forest
from studies.feedback.baseline import SETTINGS

NO_BH = {f"bh.seeding.{c}.enabled": False for c in ("pop3", "direct_collapse", "halo_mass_threshold")}


def shipped():
    return config.load_config()          # fresh from the file, untouched by the tests' legacy defaults


def test_file_defaults_are_the_study_baseline():
    cfg = shipped()
    for dotted, value in SETTINGS.items():
        section = cfg
        for part in dotted.split("."):
            section = getattr(section, part)
        assert section == value, dotted


def test_legacy_defaults_are_applied_to_the_tests():
    assert config.DEFAULT.sn.imf == presets.LEGACY_DEFAULTS["sn.imf"]


def histories():
    z = utils.z_at_time(np.linspace(float(utils.time_at_z(20.0)), float(utils.time_at_z(5.0)), 600))
    M = 10 ** np.linspace(7.5, 10.0, len(z))[None, :]
    return M, utils.growth_rates(M, z), z


def test_integrators_agree_with_the_shipped_defaults():
    M, rate, z = histories()
    cfg = shipped()
    grid, events = run_forest(M, rate, z, config=cfg), run_events(M, rate, z, config=cfg)
    assert np.isclose(grid["stars_mass"][0, -1], events["stars_mass"][0, -1], rtol=0.02)


def test_cooling_threshold_applies_to_both_integrators():
    M, rate, z = histories()
    cfg = config.override(shipped(), **{"events.cooling_mass": 1.0e11})
    assert run_forest(M, rate, z, config=cfg)["stars_mass"][0, -1] == 0.0
    assert run_events(M, rate, z, config=cfg)["stars_mass"][0, -1] == 0.0


def test_grid_wind_takes_no_more_than_the_gas():
    M, rate, z = histories()
    cfg = config.override(shipped(), **{"sn.eps_fb": 100.0})
    r = run_forest(M, rate, z, config=cfg)
    assert r["gas_mass"].min() >= 0.0
    supplied = 0.16 * (M[0, -1] - M[0, 0])
    assert 0.0 <= r["stars_mass"][0, -1] < supplied


def test_mass_loading_agn_wind_removes_metals_and_dust():
    M, rate, z = histories()
    seeded = {**NO_BH, "bh.seeding.halo_mass_threshold.enabled": True, "bh.seeding.halo_mass_threshold.M_halo_min": 3.0e8,
              "bh.seeding.halo_mass_threshold.M_seed": 1.0e5}
    quiet = config.override(shipped(), **seeded, **{"bh.eta_agn": 0.0})
    windy = config.override(shipped(), **seeded, **{"bh.eta_agn": 50.0})
    for run in (run_forest, run_events):
        a, b = run(M, rate, z, config=quiet), run(M, rate, z, config=windy)
        for key in ("gas_mass", "gas_metals", "dust_mass"):
            assert b[key][0, -1] < a[key][0, -1], key


def test_gas_that_runs_out_in_a_step_forms_stars_until_it_does():
    """Against a fine time integration of the same constant rates."""
    from ashvini.components.gas import gas_runs_out
    gas0, supply, k, ML, wind_sfr, dt = 100.0, 10.0, 0.5, 2.0, 200.0, 1.0
    ran_out, stars, fraction = gas_runs_out(gas0, supply, k, ML, wind_sfr, "delayed", 0.0, 0.0, dt)
    gas, formed, h = gas0, 0.0, 1.0e-6
    while gas > 0:
        formed += k * gas * h
        gas += (supply - ML * wind_sfr - k * gas) * h
    assert ran_out and stars == pytest.approx(formed, rel=1e-4)
    assert fraction == pytest.approx((gas0 + supply * dt - stars) / (ML * wind_sfr * dt))
