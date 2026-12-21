"""
Tests of the process functions in ``ashvini.processes``: the CGS functions agree with the older ones in solar masses, Gyr and parsecs.
"""
import numpy as np

from ashvini.constants import Msun_g
from ashvini.cosmology import MENON_POWER_2024
from ashvini.processes import angular_momentum, black_holes, feedback, halo_structure, star_formation


# ---- the CGS processes against the older functions in solar masses, Gyr and parsecs ------------------------------------------
def test_cgs_processes_agree_with_the_msun_gyr_functions():
    from ashvini.components.black_hole_slimdisk import eddington_rate_std_per_unit_mass, time_freefall_enclosed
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
