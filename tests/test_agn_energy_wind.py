"""black_holes.wind_model "msigma_energy": mass loading below M_sigma, King's energy-driven wind above it."""
import numpy as np
import pytest

from ashvini import config, utils
from ashvini.components import black_hole_pznk11 as bh
from ashvini.components.black_hole_slimdisk import king_agn_wind_rate
from ashvini.components.blackholes import agn_wind_mass_rate
from ashvini.main import run_forest

ON = config.override(**{"bh.wind_model": "msigma_energy"})
M, Z = 1e11, 6.0
M_SIGMA = float(bh.m_sigma(bh.velocity_dispersion(M, Z), ON))


def test_off_by_default():
    assert config.DEFAULT.bh.wind_model == "mass_loading"
    assert agn_wind_mass_rate(10.0, bh_mass=10 * M_SIGMA, halo_mass=M, redshift=Z) == config.DEFAULT.bh.eta_agn * 10.0


def test_mass_loading_below_m_sigma_and_energy_driven_above():
    low = agn_wind_mass_rate(10.0, bh_mass=1e-3 * M_SIGMA, halo_mass=M, redshift=Z, cfg=ON)
    high = agn_wind_mass_rate(10.0, bh_mass=30 * M_SIGMA, halo_mass=M, redshift=Z, cfg=ON)
    assert low == pytest.approx(ON.bh.eta_agn * 10.0, rel=1e-6)
    assert high == pytest.approx(float(king_agn_wind_rate(10.0, M, Z, epsilon_f=ON.bh.epsilon_f)), rel=1e-6)
    assert high > 100 * low


def test_no_halo_gives_no_energy_wind():
    assert agn_wind_mass_rate(0.0, bh_mass=0.0, halo_mass=0.0, redshift=Z, cfg=ON) == 0.0


def test_conflicting_settings_are_refused():
    with pytest.raises(ValueError):
        config.override(ON, **{"bh.sigma_feedback.enabled": True})
    with pytest.raises(ValueError):
        config.override(**{"bh.wind_model": "something"})


def test_a_massive_black_hole_takes_metals_out_with_the_gas():
    z = np.linspace(12.0, 6.0, 600)
    mass = 1e11 * np.ones((1, len(z)))
    rate = 1e10 * np.ones_like(mass)
    base = {"bh.seeding.pop3.enabled": False, "bh.seeding.direct_collapse.enabled": False, "reion.UVB_enabled": False,
            "bh.seeding.halo_mass_threshold.M_seed": 1e8, "sn.type": "no"}
    plain = run_forest(mass, rate, z, config=config.override(**base))
    strong = run_forest(mass, rate, z, config=config.override(**{**base, "bh.wind_model": "msigma_energy"}))
    assert strong["gas_mass"][0, -1] < 0.5 * plain["gas_mass"][0, -1]
    metallicity = lambda r: r["gas_metals"][0, -1] / r["gas_mass"][0, -1]
    assert metallicity(strong) == pytest.approx(metallicity(plain), rel=0.3)
