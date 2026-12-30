import numpy as np

from ashvini.processes.satellite_stripping import disc_disrupted, stellar_bound_fraction


def test_stripping_matches_smith_2016():
    f = np.array([0.0, 0.1, 1.0])
    np.testing.assert_allclose(stellar_bound_fraction(f, "all"), 1.0 - np.exp(-14.20 * f))
    # Smith et al.: after about 80 per cent of the dark matter is lost, stars have lost only about 10 per cent
    assert 0.85 < stellar_bound_fraction(0.2) <= 1.0
    assert stellar_bound_fraction(0.1, "extended") < stellar_bound_fraction(0.1, "concentrated")


def test_disc_cut_keeps_satellites_without_a_pericentre():
    np.testing.assert_array_equal(disc_disrupted([5.0, 25.0, np.nan]), [True, False, False])
