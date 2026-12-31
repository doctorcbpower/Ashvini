"""The black hole in the event integrator: the grid integrator's component, applied over each substep."""
import numpy as np
import pytest

from ashvini import utils
from ashvini.components.blackholes import make_black_hole, make_event_black_hole
from ashvini.config import DEFAULT, override
from ashvini.integrators.events import EventIntegrator, _Reservoirs

Z = np.arange(20.0, 8.0 - 1e-9, -0.1)
M = (3e7 * (1 + (20.0 - Z) * 0.5) ** 1.5)[None, :]
NO_SEEDS = {"bh.seeding.pop3.enabled": False, "bh.seeding.direct_collapse.enabled": False, "bh.seeding.halo_mass_threshold.enabled": False}
SEED_1E4 = {"reion.UVB_enabled": False, "bh.seeding.pop3.enabled": False, "bh.seeding.halo_mass_threshold.enabled": False,
            "bh.seeding.direct_collapse.M_seed": 1e4, "bh.seeding.direct_collapse.z_min": 5.0,
            "bh.seeding.direct_collapse.Z_gas_max_Zsun": 1.0, "bh.seeding.direct_collapse.M_halo_min": 1e7}


def _one_interval(model):
    return dict(dt=0.001, z_prev=15.0, z_mid=14.99, hm=2e8, gm=3e6, sm=1e5, bh=1e4)


@pytest.mark.parametrize("model", ["pznk11_freefall", "hobbs_slimdisk"])
def test_an_event_substep_is_the_grid_step_for_the_same_state(model):
    a = _one_interval(model)
    cfg = override(DEFAULT, **SEED_1E4)
    grid = make_black_hole(model, cfg, None, np.array([0.0, 0.5, 0.501]), 1)
    # the state at the start of the interval is the grid's step j = 2, of length dt, ending at t = 0.501 Gyr
    g_bh, g_rate, g_wind = grid.step(2, a["dt"], a["z_prev"], a["z_mid"], np.array([a["hm"]]), np.array([a["gm"]]),
                                     np.array([a["sm"]]), np.array([0.0]), np.array([a["bh"]]))
    res = _Reservoirs(0.5, 0.0, 0.0)
    res.bh = a["bh"]
    e_bh, e_rate, e_wind = make_event_black_hole(model, cfg, None).step(res, 0.5, 0.501, a["z_prev"], a["z_mid"], a["hm"], a["gm"], a["sm"], 0.0)
    # the same arithmetic; 0.501 - 0.5 is not exactly 0.001, hence the tolerance
    assert (e_bh, e_rate, e_wind) == pytest.approx((g_bh[0], g_rate[0], g_wind[0]), rel=1e-12)
    assert res.bh_times == [0.501] and res.bh_rates == [e_rate]


def test_the_agn_wind_can_be_delayed_by_the_accretion_of_an_earlier_substep():
    cfg = override(DEFAULT, **{**SEED_1E4, "bh.feedback_delay_time": 0.003})
    bh = make_event_black_hole("pznk11_freefall", cfg, None)
    res = _Reservoirs(0.5, 0.0, 0.0)
    res.bh = 1e4
    winds, rates = [], []
    for k in range(6):
        t_a = 0.5 + 0.001 * k
        res.bh, rate, wind = bh.step(res, t_a, t_a + 0.001, 15.0, 15.0, 2e8, 3e6 * (1 + k), 1e5, 0.0)
        rates.append(rate)
        winds.append(wind)
    assert winds[0] == winds[1] == winds[2] == 0.0                 # less than the delay has elapsed
    assert winds[3] > 0.0 and rates[3] != rates[0]
    # the wind at substep 3 (ending 0.004) is driven by the rate of the substep that ended at or before 0.001: substep 0
    expected = bh.core.wind(np.array([rates[0]]), None, np.array([15.0]), np.array([2e8]))
    assert winds[3] == pytest.approx(float(expected[0]), rel=1e-12)


def test_without_a_seeding_channel_there_is_no_black_hole():
    st, _ = EventIntegrator(override(DEFAULT, **NO_SEEDS)).run(M, np.zeros_like(M), Z)
    assert np.all(st.bh_mass == 0.0) and st.stars_mass[0, -1] > 0


def test_a_seeded_black_hole_grows_and_the_gas_budget_closes():
    e = EventIntegrator(override(DEFAULT, **SEED_1E4, **{"accretion.smoothing_t_dyn": 0.0}))     # no smoothing store to hold gas back
    st, _ = e.run(M, np.zeros_like(M), Z)
    bh = st.bh_mass[0]
    first = int(np.argmax(bh > 0))
    assert 0 < first < len(Z) // 2 and bh[-1] > 1.5 * bh[first] and np.all(np.diff(bh) >= -1e-9)
    # every Msun of gas that reached the reservoir is in the gas, the stars, the gas carried out (explosions and AGN wind) or the black hole
    supplied = utils.Omega_b / utils.Omega_m * np.sum(np.maximum(np.diff(M[0]), 0.0))
    accounted = st.gas_mass[0, -1] + st.stars_mass[0, -1] + e.ejected[0, -1] - e.returned[0, -1] + (bh[-1] - bh[first])
    assert accounted == pytest.approx(supplied, rel=1e-5)


def test_the_black_hole_takes_gas_from_the_galaxy():
    base = EventIntegrator(override(DEFAULT, **{**SEED_1E4, "bh.seeding.direct_collapse.enabled": False})).run(M, np.zeros_like(M), Z)[0]
    with_bh = EventIntegrator(override(DEFAULT, **SEED_1E4)).run(M, np.zeros_like(M), Z)[0]
    assert with_bh.gas_mass[0, -1] < base.gas_mass[0, -1] or with_bh.stars_mass[0, -1] < base.stars_mass[0, -1]


def test_the_black_hole_slot_can_be_removed_from_the_chain():
    e = EventIntegrator(override(DEFAULT, **SEED_1E4))
    e.substep_chain.remove("black_hole")
    st, _ = e.run(M, np.zeros_like(M), Z)
    assert np.all(st.bh_mass == 0.0)


def test_the_slim_disc_growth_model_runs_in_the_event_integrator():
    st, _ = EventIntegrator(override(DEFAULT, **SEED_1E4), growth_model="hobbs_slimdisk").run(M, np.zeros_like(M), Z)
    assert st.bh_mass[0, -1] >= 1e4 and np.all(np.isfinite(st.bh_mass))
