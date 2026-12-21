"""
The shared cosmology and halo-scale functions: one implementation.
"""
import numpy as np
import pytest

from ashvini.processes import halo
from ashvini.constants import G, Msun_g, pc_cm
from ashvini.cosmology import FlatLCDM, MENON_POWER_2024, PLANCK18, interpolate_tree_onto_grid
from ashvini.processes.halo_structure import virial_radius_velocity
from ashvini.utils import h_of_z, time_at_z


def _virial_directly(M, z, om, ol, H0, delta=200.0):
    """The formula written out from scratch, independent of the module under test."""
    H = H0 * 1.0e5 / (1.0e6 * pc_cm) * np.sqrt(om * (1.0 + z) ** 3 + ol)
    rho = 3.0 * H ** 2 / (8.0 * np.pi * G)
    Mg = np.asarray(M, dtype=float) * Msun_g
    R = (3.0 * Mg / (4.0 * np.pi * delta * rho)) ** (1.0 / 3.0)
    return R, np.sqrt(G * Mg / R)


@pytest.mark.parametrize("z", [0.0, 5.0, 12.5, 25.0])
def test_virial_scales_match_the_formula_written_out_directly(z):
    M = np.logspace(7, 13, 13)
    R, V = virial_radius_velocity(M * Msun_g, z, MENON_POWER_2024)       # the shared function takes grams
    R0, V0 = _virial_directly(M, z, 0.308, 0.692, 67.8)
    assert np.array_equal(R, R0) and np.array_equal(V, V0)


def test_one_zone_halo_scales_use_the_planck18_tables():
    M, z = 1e10, 7.0
    assert np.isclose(halo.hubble_s(z), h_of_z(z) * 100.0 * 1.0e5 / (1.0e6 * pc_cm), rtol=1e-14)
    assert np.isclose(halo.v_esc_cms(M, z), np.sqrt(2.0) * halo.v_circ_cms(M, z), rtol=1e-14)
    # the same halo in the two cosmologies differs by the small difference in H(z), not by a different formula
    assert np.isclose(halo.r_vir_cm(M, z), halo.r_vir_cm(M, z, cosmology=MENON_POWER_2024), rtol=0.02)


def test_paper_cosmology_is_the_menon_power_flat_lcdm():
    c = MENON_POWER_2024
    assert isinstance(c, FlatLCDM)
    assert (c.omega_m, c.omega_lambda, c.H0_km_s_mpc) == (0.308, 0.692, 67.8)
    z = np.array([5.0, 10.0, 25.0])
    assert np.array_equal(c.time_at_z(z), MENON_POWER_2024.time_at_z(z))
    assert np.allclose(c.z_at_time(c.time_at_z(z)), z, rtol=1e-12)


def test_flat_lcdm_rejects_a_curved_cosmology():
    with pytest.raises(ValueError):
        FlatLCDM(0.3, 0.6, 70.0)


def test_planck18_tables_agree_with_the_utils_tables():
    z = np.array([5.0, 12.0, 25.0])
    assert np.array_equal(PLANCK18.time_at_z(z), time_at_z(z))
