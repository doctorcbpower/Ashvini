"""The process chain (ashvini/integrators/chain.py) and its use by the grid and event integrators."""
import numpy as np
import pytest

from ashvini import utils
from ashvini.integrators.chain import Chain, Frame, Process
from ashvini.config import DEFAULT
from ashvini.integrators.events import EventIntegrator
from ashvini.integrators.grid import GridIntegrator
from ashvini.main import run_events, run_forest


class Add(Process):
    def __init__(self, name, amount):
        self.name, self.amount = name, amount

    def __call__(self, f):
        f.x = getattr(f, "x", 0) + self.amount


def test_a_chain_runs_its_processes_in_order_and_can_be_edited():
    c = Chain([Add("a", 1), Add("b", 10)])
    assert c.names == ["a", "b"] and len(c) == 2 and "a" in c
    assert c(Frame()).x == 11
    c.insert_after("a", Add("mid", 100)).insert_before("a", Add("first", 1000))
    assert c.names == ["first", "a", "mid", "b"]
    c.replace("mid", Add("mid", 0)).remove("first")
    assert c(Frame()).x == 11
    assert "mid" in c.describe()


def test_a_process_can_end_the_interval_and_names_are_checked():
    class Stop(Process):
        name = "stop"

        def __call__(self, f):
            f.stop = True
    c = Chain([Add("a", 1), Stop(), Add("b", 10)])
    assert c(Frame()).x == 1
    with pytest.raises(KeyError):
        c.remove("nope")
    with pytest.raises(ValueError):
        Chain([Add("a", 1), Add("a", 2)])
    with pytest.raises(TypeError):
        Chain([lambda f: None])


def _forest(n=3):
    hm, rate, z = utils.read_trees("tests/fixtures/merger_trees_fixture.h5", 1e10)
    return hm[:n], rate[:n], z


def test_the_grid_integrator_is_a_chain_with_the_documented_order():
    hm, rate, z = _forest()
    g = GridIntegrator()
    chain = g.build_chain(utils.time_at_z(z), hm.shape[0], np.zeros_like(hm))
    assert chain.names == ["supply", "star_formation", "black_hole", "feedback", "gas_and_stars", "metals", "dust", "floors"]


def test_removing_the_dust_process_leaves_the_rest_of_the_grid_run_unchanged():
    hm, rate, z = _forest()
    base = run_forest(hm, rate, z)
    g = GridIntegrator()
    g.edit_chain = lambda chain: chain.remove("dust")
    state, _ = g.run(hm, rate, z)
    assert base["dust_mass"].max() > 0 and np.all(state.dust_mass[:, 1:] == 0.0)
    assert np.array_equal(state.gas_mass, base["gas_mass"]) and np.array_equal(state.stars_mass, base["stars_mass"])


def test_replacing_the_black_hole_process_replaces_the_black_hole():
    hm, rate, z = _forest()

    class NoBlackHole(Process):
        name = "black_hole"

        def __call__(self, f):
            f.bh_mass_new = np.zeros(f.gas.shape)
    g = GridIntegrator()
    g.edit_chain = lambda chain: chain.replace("black_hole", NoBlackHole())
    state, _ = g.run(hm, rate, z)
    assert np.all(state.bh_mass == 0.0)
    assert run_forest(hm, rate, z)["bh_mass"].max() > 0


def test_both_integrators_use_the_same_slots_in_the_same_order():
    hm, rate, z = _forest()
    grid = GridIntegrator().build_chain(utils.time_at_z(z), hm.shape[0], np.zeros_like(hm)).names
    events = EventIntegrator().substep_chain.names
    shared = ["supply", "star_formation", "black_hole", "feedback", "gas_and_stars", "metals", "dust", "floors"]
    assert [n for n in events if n in shared] == shared and grid == shared


def test_the_shared_processes_are_the_same_objects_classes_in_both_integrators():
    hm, rate, z = _forest()
    grid = GridIntegrator().build_chain(utils.time_at_z(z), hm.shape[0], np.zeros_like(hm))
    events = EventIntegrator().substep_chain
    for name in ("star_formation", "gas_and_stars", "metals", "dust", "floors"):
        assert type(grid[name]) is type(events[name])


def test_the_event_integrator_has_a_substep_chain_and_an_explosion_chain():
    e = EventIntegrator()
    assert e.substep_chain.names == ["supply", "star_formation", "star_formation_threshold", "black_hole", "feedback", "gas_and_stars", "metals", "dust",
                                     "floors", "explosion_sampling"]
    assert e.explosion_chain.names == ["recycling_return", "halo_at_explosion", "yields", "dust_destruction", "wind", "removal",
                                       "recycling_schedule", "stored_energy", "eject"]


def test_removing_the_wind_from_the_explosion_chain_is_not_silent():
    # an explosion chain without the wind has nothing for `removal` to remove: the chain fails loudly rather than returning nonsense
    z = np.arange(20.0, 10.0 - 1e-9, -0.2)
    M = (1e7 * (1 + (20.0 - z) * 0.6))[None, :]
    e = EventIntegrator(sampler="smooth")
    e.explosion_chain.remove("wind")
    with pytest.raises(AttributeError):
        e.run(M, np.zeros_like(M), z)


def test_an_event_run_with_an_extra_process_in_the_substep_sees_every_substep():
    z = np.arange(20.0, 10.0 - 1e-9, -0.2)
    M = (1e7 * (1 + (20.0 - z) * 0.6))[None, :]
    calls = []

    class Count(Process):
        name = "count"

        def __call__(self, f):
            calls.append(f.t_b - f.t_a)
    e = EventIntegrator(sampler="smooth")
    e.substep_chain.insert_before("supply", Count())
    state, _ = e.run(M, np.zeros_like(M), z)
    assert len(calls) > len(z) and all(c >= 0 for c in calls)
    assert np.array_equal(state.stars_mass, run_events(M, np.zeros_like(M), z, sampler="smooth")["stars_mass"])
