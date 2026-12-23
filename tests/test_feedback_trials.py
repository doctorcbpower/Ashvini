"""The trial feedback prescriptions used by studies/feedback."""
import numpy as np
import pytest

from ashvini import config
from ashvini.components.disc_winds import SurfaceDensityWind, SwitchingWind
from ashvini.components.gas_cycle import GasReturn, HotReservoir, OuterDisc
from ashvini.components.preventive import PreventiveInflow, cooled_retention
from ashvini.integrators.chain import Frame
from ashvini.integrators.grid import GridIntegrator
from ashvini.processes import feedback as fb
from ashvini.state import State


def test_surface_density_loading_is_capped_by_the_supernova_energy():
    kw = dict(norm=1e9, sigma_slope=1.0, metal_slope=0.0, max_energy_fraction=0.3)
    v = 1.0e7
    cap = 0.6 * fb.E_SN_PER_STELLAR_MASS / v ** 2
    np.testing.assert_allclose(fb.surface_density_loading(np.array([10.0, 0.0]), 0.2, v, **kw), cap)
    assert fb.surface_density_loading(10.0, 0.2, v, **{**kw, "norm": 1.0}) == pytest.approx(1.0)


def test_switch_weights_run_from_momentum_to_energy():
    assert fb.energy_weight_unbinding(0.0, 1.0, 1.0) == 0.0
    assert fb.energy_weight_unbinding(1.0, 1.0, 1.0) == 0.5
    assert fb.energy_weight_density(0.0, 10.0) == 1.0
    assert fb.energy_weight_density(10.0, 10.0) == 0.5


def test_momentum_and_energy_prevention_differ_by_the_speed_ratio():
    energy = fb.infall_wind_ratio(2.0, 3.0, 1.0e7, energy_fraction=0.1)
    momentum = fb.infall_wind_ratio(2.0, 3.0, 1.0e7, energy_fraction=0.1, wind_speed_cms=4.0e7)
    assert momentum / energy == pytest.approx(0.25)


def frame(**kw):
    n = 2
    state = State.empty(n, 3)
    values = dict(state=state, j=1, dt=0.1, z=2.0, halo_mass=np.array([1.0e11, 0.0]), supply_rate=np.full(n, 1.0e8),
                  gas=np.full(n, 1.0e8), gas_new=np.full(n, 1.0e8), stars_new=np.full(n, 1.0e7), stars_formed=np.full(n, 1.0e6),
                  stars_metals=np.zeros(n), stars_metals_new=np.zeros(n), gas_metals_new=np.zeros(n), dust_new=np.zeros(n),
                  bh_accretion=0.0)
    values.update(kw)
    return Frame(**values)


def test_prevention_needs_star_formation_and_a_halo():
    f = frame()
    PreventiveInflow(0.3)(f)
    np.testing.assert_array_equal(f.supply_rate, 1.0e8)
    f = frame()
    f.state.sfr[:] = 1.0e8
    PreventiveInflow(0.3, retained=cooled_retention("mix"))(f)
    assert 0 < f.supply_rate[0] < 1.0e8 and f.supply_rate[1] == 1.0e8


def test_reservoirs_conserve_mass():
    hot, outer = HotReservoir(2), OuterDisc(2, 3.0)
    for process, store in ((hot, lambda: hot.hot), (outer, lambda: outer.outer)):
        f = frame()
        process(f)
        np.testing.assert_allclose(store() + f.supply_rate * f.dt, 1.0e7, rtol=1e-12)


def test_gas_return_conserves_mass():
    f = frame()
    f.supply_rate = np.full(2, 0.0)
    process = GasReturn(2, return_fraction=0.4)
    before = f.gas_new + f.stars_new
    process(f)
    removed_by_wind = 1.0e8 - 1.0e6 - 1.0e8                       # negative here, floored at zero
    assert removed_by_wind < 0
    np.testing.assert_allclose(f.gas_new + f.stars_new + process.ejected, before)


@pytest.mark.parametrize("make", [
    lambda c, it, cfg: c.replace("feedback", SurfaceDensityWind(c["feedback"], it.star_formation, cfg, norm=100, sigma_slope=0.6)),
    lambda c, it, cfg: c.replace("feedback", SwitchingWind(c["feedback"], it.star_formation, cfg, mode="unbind")),
    lambda c, it, cfg: c.insert_after("feedback", PreventiveInflow(0.3)),
])
def test_each_trial_runs_in_the_grid_integrator(make):
    cfg = config.override(**{"disc.enabled": True, "disc.star_formation_law": "schmidt_kennicutt", "sn.type": "instantaneous"})
    z = np.linspace(10.0, 2.0, 200)
    mass = np.geomspace(1.0e8, 1.0e11, 200)[None, :]
    rate = np.full_like(mass, 3.0e10)
    plain = GridIntegrator(cfg).run(mass, rate, z)[0].stars_mass[0, -1]
    it = GridIntegrator(cfg)
    it.edit_chain = lambda c: make(c, it, cfg)
    stars = it.run(mass, rate, z)[0].stars_mass[0, -1]
    assert np.isfinite(stars) and stars > 0 and stars != plain
