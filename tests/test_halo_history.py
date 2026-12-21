"""HaloHistory: the mass of a halo between the nodes of its history, including a merger given as two nodes at the same redshift."""
import numpy as np
import pytest

from ashvini.trees.trajectory import HaloHistory


def test_merger_as_two_nodes_at_one_redshift_is_a_step():
    # forward in time: (z, M) = the mass before the merger, then the mass after it, at the same z
    z = np.array([10.0, 8.0, 8.0, 6.0])
    M = np.array([1.0e6, 2.0e6, 6.0e6, 8.0e6])
    h = HaloHistory(M, z)
    assert h.mass_at_z(8.0 + 1e-6) == pytest.approx(2.0e6, rel=1e-5)   # earlier than the merger: the mass before it
    assert h.mass_at_z(8.0 - 1e-6) == pytest.approx(6.0e6, rel=1e-5)   # later than the merger: the mass after it
    assert h.mass_at_z(9.0) == pytest.approx(np.sqrt(1.0e6 * 2.0e6), rel=1e-12)   # ln M is linear in z between nodes


def test_many_mergers_keep_every_step_in_order():
    rng = np.random.default_rng(1)
    zs = np.linspace(15.0, 5.0, 200)
    before = np.exp(np.cumsum(rng.uniform(0.0, 0.05, 200))) * 1e6
    after = before * rng.uniform(1.0, 1.5, 200)
    z = np.repeat(zs, 2); M = np.ravel(np.column_stack([before, after]))      # forward in time: before, after, at each z
    h = HaloHistory(M, z)
    for k in range(1, 199):                                   # the first and last nodes have no history on one side
        assert h.mass_at_z(zs[k] + 1e-9) == pytest.approx(before[k], rel=1e-6)
        assert h.mass_at_z(zs[k] - 1e-9) == pytest.approx(after[k], rel=1e-6)


def test_input_order_does_not_change_the_history():
    z = np.array([10.0, 8.0, 8.0, 6.0]); M = np.array([1.0e6, 2.0e6, 6.0e6, 8.0e6])
    a, b = HaloHistory(M, z), HaloHistory(M[::-1], z[::-1])      # the same history given backwards in time
    for x in (9.0, 8.0 + 1e-6, 8.0 - 1e-6, 7.0):
        assert a.mass_at_z(x) == pytest.approx(b.mass_at_z(x), rel=1e-12)
