"""The Bower et al. (2017) equations and the optional grid processes built on them."""
import numpy as np

from ashvini import config
from ashvini.components.blackholes import agn_wind_mass_rate
from ashvini.components.buoyancy import BuoyancyWind, BuoyantBlackHole
from ashvini.constants import G, Msun_g, c
from ashvini.cosmology import FlatLCDM
from ashvini.integrators.chain import Frame
from ashvini.processes import buoyancy
from ashvini.processes.halo_structure import nfw_dark_matter_mass, virial_radius_velocity

COSMOLOGY = FlatLCDM(0.307, 0.693, 67.77)


def test_loading_follows_eq_6_and_stops_at_the_critical_mass():
    M_crit = buoyancy.critical_mass(1.0)
    beta = buoyancy.mass_loading(np.array([0.0, 0.1 * M_crit, 2.0 * M_crit]), 1.0)
    assert np.allclose(beta, [0.0, 10.0 ** (8.0 / 9.0), 0.0])


def test_seed_growth_time():
    # a seed at density N0 diverges after T_INF_GYR (eq. 2)
    assert np.isfinite(buoyancy.bondi_growth(buoyancy.M_SEED, buoyancy.N0, 0.999 * buoyancy.T_INF_GYR))
    assert np.isinf(buoyancy.bondi_growth(buoyancy.M_SEED, buoyancy.N0, 1.001 * buoyancy.T_INF_GYR))


def test_binding_energy_limit_matches_a_numerical_integral():
    M, z, h = 1.0e12, 0.0, 0.6777
    conc = 5.71 * (M / (2.0e12 / h)) ** -0.084
    x = buoyancy.X0
    r = np.linspace(0.0, x, 20000)[1:]
    mass = nfw_dark_matter_mass(M, r, c_nfw=conc, f_b=0.0) * Msun_g
    R = float(virial_radius_velocity(M * Msun_g, z, COSMOLOGY)[0])
    energy = np.sum(G * 0.5 * (mass[1:] + mass[:-1]) / (0.5 * (r[1:] + r[:-1]) * R) * np.diff(mass))
    expected = energy / (buoyancy.EPSILON * c ** 2) / Msun_g
    assert np.isclose(buoyancy.binding_energy_limit(M, z, COSMOLOGY), expected, rtol=1e-3)
    assert buoyancy.binding_energy_limit(0.0, z, COSMOLOGY) == 0.0


def _frame(halo_mass, bh_mass, gas=1.0e10):
    n = len(halo_mass)
    return Frame(z=0.0, dt=0.1, halo_mass=np.array(halo_mass), bh_mass=np.array(bh_mass), gas=np.full(n, gas),
                 supply_rate=np.ones(n))


def test_black_hole_seeds_stays_under_the_limit_and_starves():
    f = _frame([1.0e9, 1.0e11, 1.0e13], [0.0, 0.0, 1.0e8])
    BuoyantBlackHole(COSMOLOGY, starve=True)(f)
    assert f.bh_mass_new[0] == 0.0 and f.bh_mass_new[1] >= buoyancy.M_SEED
    assert np.isclose(f.bh_mass_new[2], buoyancy.binding_energy_limit(1.0e13, 0.0, COSMOLOGY))
    assert np.allclose(f.supply_rate, [1.0, 1.0, 0.0])
    assert f.agn_wind == 0.0


def test_a_seed_above_the_limit_of_a_small_halo_does_not_starve_it():
    f = _frame([1.0e10], [0.0])
    BuoyantBlackHole(COSMOLOGY, starve=True)(f)
    assert buoyancy.binding_energy_limit(1.0e10, 0.0, COSMOLOGY) < f.bh_mass_new[0]
    assert np.allclose(f.supply_rate, 1.0)


def test_accretion_is_limited_by_the_gas():
    f = _frame([1.0e13], [1.0e8], gas=1.0e5)
    BuoyantBlackHole(COSMOLOGY, starve=False)(f)
    assert np.isclose(f.bh_mass_new[0], 1.0e8 + 1.0e5 + 0.1) and np.allclose(f.supply_rate, 1.0)


def test_black_hole_can_use_the_model_agn_wind():
    cfg = config.override(**{"bh.wind_model": "msigma_energy"})
    f = _frame([1.0e13], [1.0e8])
    BuoyantBlackHole(COSMOLOGY, starve=False, wind_cfg=cfg)(f)
    expected = agn_wind_mass_rate(f.bh_accretion, bh_mass=f.bh_mass_new, halo_mass=f.halo_mass, redshift=0.0, cfg=cfg)
    assert np.allclose(f.agn_wind, expected) and f.agn_wind[0] > 0


def test_wind_replaces_only_the_loading():
    def model(f):
        f.ML, f.wind_sfr = 5.0, "kept"
    f = Frame(z=0.0, halo_mass=np.array([1.0e11, 1.0e13]))
    BuoyancyWind(model)(f)
    assert f.ML[0] > 0 and f.ML[1] == 0.0 and f.wind_sfr == "kept"
