import numpy as np

from ashvini.analysis.photometry import v_magnitude

# a made-up table: luminosity 1 per Msun formed below 1 Gyr, 0.1 above, half as much at the higher metallicity
TABLE = {"log_age_yr": np.array([6.0, 8.999, 9.001, 10.2]), "logzsol": np.array([-2.0, 0.0]),
         "lum": np.array([[1.0, 1.0, 0.1, 0.1], [0.5, 0.5, 0.05, 0.05]]), "z_sun": 0.02}


def test_old_burst_and_no_stars():
    t = np.array([1.0, 1.1, 13.0])
    stars = np.array([[0.0, 560.0, 560.0], [0.0, 0.0, 0.0]])
    metals = stars * 0.02 * 10.0 ** -2.0                                  # the lower tabulated metallicity
    m = v_magnitude(TABLE, t, stars, metals, 0.44)
    np.testing.assert_allclose(m[0], -2.5 * np.log10(1000.0 * 0.1))       # 560 Msun surviving is 1000 formed
    assert np.isnan(m[1])
