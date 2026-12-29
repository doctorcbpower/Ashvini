"""A merger is a step in the halo mass. Gas supplied after a time on the step must not include the step again."""
import copy

import numpy as np
import pytest

from ashvini import utils
from ashvini.integrators.events import EventIntegrator
from ashvini.trees.trajectory import HaloHistory


@pytest.mark.parametrize("integrated_supply", [False, True])
@pytest.mark.parametrize("after", [0.0, 1e-6])
def test_supply_from_a_merger_step_excludes_the_step(integrated_supply, after):
    history = HaloHistory(np.array([4e5, 4e5, 1e6, 1e6]), np.array([12.0, 10.0, 10.0, 8.0]))
    events = EventIntegrator(integrated_supply=integrated_supply)
    events.cfg = copy.deepcopy(events.cfg)      # the default configuration is shared
    events.cfg.reion.UVB_enabled, events.cfg.reion.z_reion = True, 5.0
    start = float(utils.time_at_z(10.0)) + after
    while history.mass_at_t(start) < 5e5:
        start = np.nextafter(start, np.inf)
    assert events.supply(history, start, history.t_max) == pytest.approx(0.0, abs=1e-6 * events.f_b * 1e6)
    total = events.supply(history, history.t_min, history.t_max)
    assert total == pytest.approx(events.f_b * 6e5, rel=1e-3)
