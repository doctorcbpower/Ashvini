import numpy as np

from ashvini.analysis.satellite_detection import detected, surface_brightness


def test_surface_brightness_of_bootes_i():
    # M_V = -6.02 and a half-light radius of 215 pc: the Local Volume Database gives 29.21 mag/arcsec^2
    assert abs(surface_brightness(-6.02, 214.95) - 29.21) < 0.05


def test_limits():
    M_V = np.array([-6.0, -2.0, -6.0, -6.0, np.nan])
    d = np.array([66.0, 200.0, 66.0, 66.0, 66.0])
    r = np.array([200.0, 100.0, 2000.0, 5.0, 200.0])          # found; too faint and far; too diffuse; too small; no stars
    np.testing.assert_array_equal(detected(M_V, d, r), [True, False, False, False, False])
    np.testing.assert_array_equal(detected(M_V, d, r, "deep"), [True, True, False, False, False])
