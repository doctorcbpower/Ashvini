"""Gas return in the event integrator, and the cooling gate of the grid integrator."""
import numpy as np

from ashvini import config
from ashvini.components.delay import LifetimeDistributionDelay
from ashvini.components.gates import GatedStarFormation
from ashvini.integrators.events import EventIntegrator
from ashvini.integrators.grid import GridIntegrator

Z = np.linspace(12.0, 6.0, 200)
HM = np.full((1, 200), 1.0e9)
NO_BH = {f"bh.seeding.{c}.enabled": False for c in ("pop3", "direct_collapse", "halo_mass_threshold")}


def _run(cls, R, **over):
    cfg = config.override(**{"sf.return_fraction": R, "sn.wind_model": "energy", "sn.eps_fb": 0.0, "reion.UVB_enabled": False, **NO_BH, **over})
    it = cls(cfg, sampler="stochastic", seed=1) if cls is EventIntegrator else cls(cfg)
    state, _ = it.run(HM, np.zeros_like(HM), Z, gas_mass0=1.0e7)
    return it, state


def test_event_gas_return_matches_the_grid_and_keeps_every_supernova():
    events, a = _run(EventIntegrator, 0.44)
    _, b = _run(GridIntegrator, 0.44)
    assert np.isclose(a.stars_mass[0, -1], b.stars_mass[0, -1], rtol=0.02)
    assert np.isclose(a.stars_mass[0, -1] + a.gas_mass[0, -1], 1.0e7, rtol=1e-6)
    # supernovae come from all the stars formed, not the surviving ones
    expected = events.nu_SN * a.stars_mass[0, -1] / 0.56
    assert abs(events.explosions[0] - expected) < 0.05 * expected


def test_a_gated_halo_records_no_star_formation():
    cfg = config.override(**{"sn.wind_model": "energy", "events.cooling_mass": 1.0e10, "reion.UVB_enabled": False, **NO_BH})
    it = GridIntegrator(cfg)
    it.star_formation = GatedStarFormation(it.star_formation, cfg)
    state, _ = it.run(HM, np.zeros_like(HM), Z, gas_mass0=1.0e7)
    assert state.stars_mass[0, -1] == 0.0 and state.sfr.max() == 0.0 and np.isclose(state.gas_mass[0, -1], 1.0e7)


def test_grid_lifetime_delay_counts_all_the_stars_formed():
    cosmic_time = np.linspace(0.0, 1.0, 101)
    survivors = np.arange(101.0)[None, :]
    wind = []
    for R in (0.0, 0.44):
        cfg = config.override(**{"sn.delay_distribution": "stellar_lifetimes", "sf.return_fraction": R})
        state = type("S", (), {"stars_mass": survivors})
        wind.append(LifetimeDistributionDelay(cfg, cosmic_time).wind_sfr(100, "delayed", 0.0, np.zeros(1), state)[0])
    assert wind[0] > 0 and np.isclose(wind[1], wind[0] / 0.56)
