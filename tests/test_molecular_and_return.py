"""The options used for Kravtsov & Manwadkar (2022): H2 star formation, mass return, hot-mode cut, preventive factor, wind metals."""
import numpy as np
import pytest

from ashvini import config
from ashvini.components.gas import gas_and_stars_step
from ashvini.components.inflow import CosmicInflow
from ashvini.integrators.events import EventIntegrator
from ashvini.main import run_forest
from ashvini.processes.molecular_hydrogen import h2_fraction_gd14, h2_mass_within

MOLECULAR = {"disc.enabled": True, "disc.star_formation_law": "molecular", "sn.type": "instantaneous"}


def test_h2_fraction_follows_the_erratum_equations():
    d, u_mw = 0.3, 0.5
    g, u = np.hypot(d, 0.17), 0.001 + 0.1 * u_mw
    sigma_r1 = 50.0 / g * u ** 0.5 / (1 + 1.69 * u ** 0.5)
    alpha = 0.5 + 1 / (1 + (u_mw * d ** 2 / 600) ** 0.5)
    ratio = (20.0 / sigma_r1) ** alpha
    assert h2_fraction_gd14(20.0, d, u_mw) == pytest.approx(ratio / (1 + ratio))
    assert h2_fraction_gd14(sigma_r1, d, u_mw) == pytest.approx(0.5)


def test_h2_mass_integral_against_a_fine_sum():
    m, r_d, d, u, threshold = 1e8, 0.8, 0.2, 0.01, 0.2
    sigma0 = m / (2 * np.pi * (r_d * 1e3) ** 2)
    edges = np.linspace(0, np.log(sigma0 / threshold), 200001)
    x = 0.5 * (edges[1:] + edges[:-1])
    brute = m * np.sum(h2_fraction_gd14(sigma0 * np.exp(-x), d, u) * np.exp(-x) * x * np.diff(edges))
    assert h2_mass_within(np.inf, m, r_d, d, u, threshold) == pytest.approx(brute, rel=1e-3)
    assert h2_mass_within(r_d, m, r_d, d, u, threshold) < brute
    assert h2_mass_within(np.inf, 0.0, r_d, d, u, threshold) == 0.0
    assert h2_mass_within(np.inf, 1.0, 10.0, d, u, threshold) == 0.0     # all of it below the self-shielding threshold


@pytest.mark.parametrize("kind", ["instantaneous", "delayed"])
def test_mass_return_conserves_mass(kind):
    gas, supply, B, ML, sfr, R, dt = 1e8, 3e8, 0.7, 2.0, 5e7, 0.44, 0.1
    new, formed, forcing, decay = gas_and_stars_step(gas, supply, B, ML, sfr, kind, 0.0, 0.0, dt, return_fraction=R)
    gross = formed / (1 - R)
    wind = ML * gross if kind == "instantaneous" else ML * sfr * dt
    assert new + formed + wind == pytest.approx(gas + supply * dt)


def test_hot_cut_and_preventive_factor_scale_the_inflow():
    z = np.array([8.0, 7.9])
    mass, rate = np.full((1, 2), 4e11), np.full((1, 2), 1e11)
    off = {"accretion.smoothing_t_dyn": 0.0, "reion.UVB_enabled": False}
    plain = CosmicInflow(config.override(**off)).rate(z, mass, rate)
    cut = CosmicInflow(config.override(**off, **{"accretion.hot_mass_Msun": 4e11, "accretion.preventive_factor": 0.6})).rate(z, mass, rate)
    assert cut == pytest.approx(0.6 * 0.5 * plain)     # s(1, phi) = 0.5 at the transition mass


def test_molecular_run_forms_stars_and_wind_metals_leave_with_enhancement():
    z = np.linspace(12.0, 6.0, 400)
    mass = np.logspace(9, 10.5, len(z))[None]
    rate = np.full_like(mass, 3e10)
    a = run_forest(mass, rate, z, config=config.override(**MOLECULAR))
    b = run_forest(mass, rate, z, config=config.override(**MOLECULAR, **{"metals.wind_enhancement": 2.0}))
    assert a["stars_mass"][0, -1] > 0
    assert b["gas_metals"][0, -1] < a["gas_metals"][0, -1]


def test_event_integrator_refuses_what_it_does_not_have():
    for over in (MOLECULAR, {"sf.return_fraction": 0.4}):
        with pytest.raises(NotImplementedError):
            EventIntegrator(config.override(**over))


def test_return_fraction_is_checked():
    with pytest.raises(ValueError):
        config.override(**{"sf.return_fraction": 1.0})
