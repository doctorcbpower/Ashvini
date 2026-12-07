"""
Tests of the paper-agnostic process functions in ``ashvini.processes``: they equal the frozen module's functions where the
two overlap, and the CGS functions agree with the older ones in solar masses, Gyr and parsecs.
"""
import numpy as np

from ashvini import reservoir_stock as frozen
from ashvini.constants import Msun_g
from ashvini.cosmology import MENON_POWER_2024
from ashvini.processes import angular_momentum, black_holes, feedback, halo_structure, star_formation


# ---- the process functions against the frozen module -----------------------------------------------------------------------
def test_processes_equal_frozen_functions():
    rng = np.random.default_rng(1)
    M0 = 10 ** rng.uniform(1, 8, 50)
    A = 10 ** rng.uniform(0, 9, 50)
    assert np.array_equal(black_holes.strict_eddington_step(M0, A, 19.9, 0.01), frozen.strict_eddington_step(M0, A, 19.9, 0.01))
    hm = 10 ** rng.uniform(7, 11, 50)
    # the processes take grams, the frozen functions solar masses
    hm_g = hm * Msun_g
    assert np.array_equal(angular_momentum.median_specific_angular_momentum(hm_g, 8.0, MENON_POWER_2024), frozen.median_specific_angular_momentum(hm, 8.0))
    assert np.array_equal(halo_structure.nfw_dark_matter_mass(hm, 0.01), frozen.nfw_dark_matter_mass(hm, 0.01))
    enc = 10 ** rng.uniform(3, 9, 50)
    assert np.array_equal(angular_momentum.ln_jthresh(enc * Msun_g, 3e20), frozen.ln_jthresh(enc, 3e20))
    assert np.array_equal(star_formation.star_formation_demand(enc, 0.01, 0.015, 0.002), frozen.star_formation_demand(enc, 0.01, 0.015, 0.002))
    assert np.allclose(feedback.momentum_agn_wind_rate(A, hm_g, 8.0, 0.1), frozen.momentum_agn_wind_rate(A, hm, 8.0, 0.1), rtol=1e-13, atol=0)


def test_nuclear_transfer_equals_frozen():
    rng = np.random.default_rng(2)
    n_h, n_c = 4, 12

    def state():
        m = 10 ** rng.uniform(3, 6, (n_h, n_c))
        ln_jmed = rng.normal(52.0, 0.3, (n_h, n_c))
        F_up = rng.uniform(0.3, 0.9, (n_h, n_c))
        F_cur = F_up * rng.uniform(0.0, 0.2, (n_h, n_c))
        return m, ln_jmed, F_up, F_cur, np.full((n_h, n_c), -np.inf)

    base = state()
    threshold = rng.normal(51.8, 0.2, n_h)
    a = [x.copy() for x in base]
    b = [x.copy() for x in base]
    Ta = angular_momentum.nuclear_transfer(a[0], a[1], a[2], a[3], a[4], threshold, 0.5, n_c)
    Tb = frozen.nuclear_transfer(b[0], b[1], b[2], b[3], b[4], threshold, 0.5, n_c)
    assert np.array_equal(Ta, Tb)
    for x, y in zip(a, b):
        assert np.array_equal(x, y)


# ---- the CGS processes against the older functions in solar masses, Gyr and parsecs ------------------------------------------
def test_cgs_processes_agree_with_the_msun_gyr_functions():
    from ashvini.black_holes_growth_slimdisk import eddington_rate_std_per_unit_mass, time_freefall_enclosed
    from ashvini.constants import Gyr_s, pc_cm
    from ashvini.processes import free_fall
    rng = np.random.default_rng(3)
    enc = 10 ** rng.uniform(3, 9, 40)
    # free-fall time: g and cm in, s out
    t = free_fall.free_fall_time(enc * Msun_g, 100.0 * pc_cm) / Gyr_s
    assert np.allclose(t, time_freefall_enclosed(enc, R_nuc_pc=100.0), rtol=1e-13, atol=0)
    assert np.isinf(free_fall.free_fall_time(np.array([0.0, -1.0]), 1e20)).all()
    # Eddington rate: 1/s in, 1/Gyr out
    for eps in (0.05, 0.1, 0.2):
        assert np.isclose(black_holes.eddington_rate_per_unit_mass(eps) * Gyr_s, eddington_rate_std_per_unit_mass(eps), rtol=1e-13)
    # torque supply is positive for positive gas, stars and black hole
    gas, stars, bh = 10 ** rng.uniform(4, 8, 40), 10 ** rng.uniform(3, 7, 40), 10 ** rng.uniform(3, 7, 40)
    cgs = black_holes.torque_supply_rate(gas * Msun_g, stars * Msun_g, bh * Msun_g, 100.0 * pc_cm)
    assert np.all(cgs > 0)
