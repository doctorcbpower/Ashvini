"""The disc option: a disc size for the gas and a star formation threshold that depends on it (components/disc.py)."""
import numpy as np
import pytest

from ashvini.processes import halo
from ashvini import utils
from ashvini.components import disc
from ashvini.components.disc import make_star_formation
from ashvini.components.star_formation import FreeFallStarFormation
from ashvini.config import DEFAULT, override
from ashvini.integrators.grid import GridIntegrator
from ashvini.main import run_events, run_forest
from ashvini.constants import Msun_g, kpc_cm
from ashvini.cosmology import MENON_POWER_2024
from ashvini.processes.halo_structure import virial_radius_velocity

NO_SEEDS = {"bh.seeding.pop3.enabled": False, "bh.seeding.direct_collapse.enabled": False,
            "bh.seeding.halo_mass_threshold.enabled": False, "reion.UVB_enabled": False}


def history(M_start=2e7, M_end=2e9, z0=20.0, z1=8.0, n=120):
    z = np.linspace(z0, z1, n)
    M = np.exp(np.log(M_start) + (z0 - z) / (z0 - z1) * (np.log(M_end) - np.log(M_start)))[None, :]
    return M, np.maximum(np.gradient(M, utils.time_at_z(z), axis=1), 0.0), z


def test_disc_is_off_by_default():
    assert DEFAULT.disc.enabled is False


def test_scale_length_is_spin_times_virial_radius_over_root_two_as_in_the_reservoir_model():
    cfg = override(DEFAULT, **{"disc.spin_parameter": 0.04})
    for M, z in ((1e8, 5.0), (1e10, 5.0), (1e10, 10.0)):
        R_vir, _ = virial_radius_velocity(M * Msun_g, z, MENON_POWER_2024)
        expected_kpc = 0.04 * float(R_vir) / np.sqrt(2.0) / kpc_cm
        assert float(disc.scale_length_kpc(M, z, cfg)) == pytest.approx(expected_kpc, rel=5e-3)   
    doubled = override(cfg, **{"disc.angular_momentum_ratio": 2.0})
    assert float(disc.scale_length_kpc(1e9, 6.0, doubled)) == pytest.approx(2.0 * float(disc.scale_length_kpc(1e9, 6.0, cfg)), rel=1e-12)
    assert float(disc.scale_length_kpc(0.0, 6.0, cfg)) == 0.0


def test_star_forming_fraction_is_the_gas_inside_the_critical_radius():
    sigma0, crit = 40.0, 5.0
    R_d = 1.0
    r = np.linspace(0.0, 30.0, 600001)
    sigma = sigma0 * np.exp(-r / R_d)
    mass_density = 2.0 * np.pi * r * sigma
    total = np.trapezoid(mass_density, r)
    inside = np.trapezoid(np.where(sigma > crit, mass_density, 0.0), r)
    assert float(disc.star_forming_fraction(sigma0, crit)) == pytest.approx(inside / total, rel=1e-4)
    assert float(disc.star_forming_fraction(3.0, 5.0)) == 0.0          # the centre is already below the threshold
    assert float(disc.star_forming_fraction(0.0, 5.0)) == 0.0
    assert float(disc.star_forming_fraction(3.0, 0.0)) == 1.0          # no threshold
    f = disc.star_forming_fraction(np.logspace(0, 6, 50), 5.0)
    assert np.all(np.diff(f) >= 0) and f[-1] > 0.999                   # more gas, or a smaller disc: a larger fraction


def test_central_surface_density_of_an_exponential_disc():
    # 2 pi R_d^2 Sigma_0 is the total mass: 1e8 Msun in R_d = 1 kpc gives 1e8 / (2 pi 1e6 pc^2)
    assert float(disc.central_surface_density(1e8, 1.0)) == pytest.approx(1e8 / (2 * np.pi * 1e6), rel=1e-12)
    assert float(disc.central_surface_density(1e8, 0.0)) == 0.0


@pytest.mark.parametrize("stepper", ["grid", "events"])
def test_no_threshold_gives_the_model_without_a_disc(stepper):
    M, Mdot, z = history()
    base = override(DEFAULT, **NO_SEEDS)
    with_disc = override(base, **{"disc.enabled": True, "disc.critical_surface_density_Msun_pc2": 0.0})
    if stepper == "grid":
        a, b = run_forest(M, Mdot, z, config=base), run_forest(M, Mdot, z, config=with_disc)
    else:
        kw = {"sn.m_sn_max": 100.0, "sn.delay_distribution": "stellar_lifetimes"}
        a = run_events(M[:, ::4], Mdot[:, ::4], z[::4], config=override(base, **kw))
        b = run_events(M[:, ::4], Mdot[:, ::4], z[::4], config=override(with_disc, **kw))
    for key in ("gas_mass", "stars_mass", "gas_metals", "stars_metals", "dust_mass"):
        assert np.allclose(a[key], b[key], rtol=1e-12, atol=0.0), key


def test_a_very_large_spin_spreads_the_gas_too_thin_to_form_stars():
    M, Mdot, z = history()
    spread = override(DEFAULT, **{**NO_SEEDS, "disc.enabled": True, "disc.spin_parameter": 50.0})
    r = run_forest(M, Mdot, z, config=spread)
    assert r["stars_mass"][0, -1] == 0.0
    assert r["gas_mass"][0, -1] > 0.0
    e = run_events(M[:, ::4], Mdot[:, ::4], z[::4], config=override(spread, **{"sn.m_sn_max": 100.0, "sn.delay_distribution": "stellar_lifetimes"}))
    assert e["stars_mass"][0, -1] == 0.0


def test_without_feedback_the_threshold_can_only_reduce_the_stars_and_the_gas_waits():
    M, Mdot, z = history()
    base = override(DEFAULT, **{**NO_SEEDS, "sn.type": "no"})
    with_disc = override(base, **{"disc.enabled": True, "disc.critical_surface_density_Msun_pc2": 20.0})
    a, b = run_forest(M, Mdot, z, config=base), run_forest(M, Mdot, z, config=with_disc)
    assert b["stars_mass"][0, -1] < a["stars_mass"][0, -1]
    assert b["gas_mass"][0, -1] > a["gas_mass"][0, -1]
    supplied = a["gas_mass"][0, -1] + a["stars_mass"][0, -1]
    assert b["gas_mass"][0, -1] + b["stars_mass"][0, -1] == pytest.approx(supplied, rel=1e-6)     # nothing is lost


def test_the_star_forming_fraction_changes_smoothly_in_time():
    # a high threshold, so that the fraction passes through the whole range as the halo grows
    M, Mdot, z = history(n=300)
    cfg = override(DEFAULT, **{**NO_SEEDS, "disc.enabled": True, "disc.critical_surface_density_Msun_pc2": 400.0})
    r = run_forest(M, Mdot, z, config=cfg)
    f = disc.diagnostics(r["halo_mass"], r["gas_mass"], z, cfg)["star_forming_fraction"][0]
    assert f[5:].min() < 0.3 and f.max() > 0.6                  # the threshold bites, and is then passed
    assert np.max(np.abs(np.diff(f[3:]))) < 0.1                 # no switching on and off from step to step (the first steps fill an empty halo)


def test_events_conserve_baryons_with_a_disc_threshold_and_form_stars_only_once_the_gas_is_dense_enough():
    M, Mdot, z = history()
    cfg = override(DEFAULT, **{**NO_SEEDS, "accretion.smoothing_t_dyn": 0.0, "disc.enabled": True, "sn.m_sn_max": 100.0,
                               "sn.delay_distribution": "stellar_lifetimes", "sn.wind_model": "momentum", "sn.f_p": 0.76})
    Ms = M[:, ::2]
    r = run_events(Ms, Mdot[:, ::2], z[::2], config=cfg, gas_mass0=1e3)
    supplied = 1e3 + (utils.Omega_b / utils.Omega_m) * (Ms[0, -1] - Ms[0, 0])
    assert r["gas_mass"][0, -1] + r["stars_mass"][0, -1] + r["ejected_mass"][0, -1] == pytest.approx(supplied, rel=1e-9)
    first = int(np.argmax(r["stars_mass"][0] > 0))
    assert first > 0 and r["gas_mass"][0, first - 1] > 0              # the gas waited
    sigma0 = disc.diagnostics(r["halo_mass"], r["gas_mass"], z[::2], cfg)["central_surface_density"][0]
    assert sigma0[first - 1] < cfg.disc.critical_surface_density_Msun_pc2 or first == 1


def test_a_star_formation_law_written_for_rate_coefficient_still_works_in_the_grid_integrator():
    class Faster(FreeFallStarFormation):
        def rate_coefficient(self, redshift):
            return 2.0 * super().rate_coefficient(redshift)
    M, Mdot, z = history()
    integrator = GridIntegrator(override(DEFAULT, **NO_SEEDS))
    plain, _ = integrator.run(M, Mdot, z)
    integrator.star_formation = Faster(integrator.cfg)
    faster, _ = integrator.run(M, Mdot, z)
    assert faster.stars_mass[0, -1] > plain.stars_mass[0, -1]


SK = {"disc.enabled": True, "disc.star_formation_law": "schmidt_kennicutt"}


def test_schmidt_kennicutt_rate_is_the_relation_integrated_over_the_exponential_disc():
    cfg = override(DEFAULT, **SK)
    M, z, gas = 1e9, 8.0, 3e7
    R_d = float(disc.scale_length_kpc(M, z, cfg))
    sigma0 = float(disc.central_surface_density(gas, R_d))               # Msun/pc^2
    r = np.linspace(0.0, 40.0 * R_d, 400001)
    sigma_sfr = 2.5e-4 * (sigma0 * np.exp(-r / R_d)) ** 1.4              # Msun/yr/kpc^2, r in kpc
    sfr_per_gyr = np.trapezoid(2.0 * np.pi * r * sigma_sfr, r) * 1.0e9
    B = float(make_star_formation(cfg).halo_rate_coefficient(z, M, gas))
    assert B * gas == pytest.approx(sfr_per_gyr, rel=1e-4)
    assert float(make_star_formation(cfg).halo_rate_coefficient(z, M, 0.0)) == 0.0


def test_schmidt_kennicutt_slope_one_is_a_constant_depletion_time():
    cfg = override(DEFAULT, **{**SK, "disc.schmidt_kennicutt_slope": 1.0})
    law = make_star_formation(cfg)
    a, b = law.halo_rate_coefficient(8.0, 1e9, 1e6), law.halo_rate_coefficient(8.0, 1e9, 1e8)
    assert float(a) == pytest.approx(float(b), rel=1e-12)


def test_a_rate_set_by_the_disc_dynamical_time_is_the_usual_rate_with_a_rescaled_efficiency():
    """For R_d proportional to R_vir the disc dynamical time is a fixed multiple of 1/H(z): nothing new, only a different efficiency."""
    class DiscTime(FreeFallStarFormation):
        def __init__(self, cfg, eps_d):
            super().__init__(cfg); self.cfg, self.eps_d = cfg, eps_d

        def halo_rate_coefficient(self, redshift, halo_mass, gas_mass):
            R_d = disc.scale_length_kpc(halo_mass, redshift, self.cfg)
            V = halo.v_circ_cms(halo_mass, redshift) / 1.0e5
            return self.eps_d * V / R_d / 0.9778
    M, Mdot, z = history()
    # unsmoothed: the history runs out of gas at one step, where rounding in eps shows up as a per cent difference
    base = {**NO_SEEDS, "accretion.smoothing_t_dyn": 0.0}
    spin, jd, eps_d = 0.035, 1.0, 0.015
    cfg = override(DEFAULT, **{**base, "disc.enabled": True, "disc.spin_parameter": spin, "disc.angular_momentum_ratio": jd})
    integrator = GridIntegrator(cfg)
    integrator.star_formation = DiscTime(cfg, eps_d)
    disc_state, _ = integrator.run(M, Mdot, z)
    eps = eps_d * 0.141 * 10.0 * np.sqrt(2.0) / (jd * spin)                    # = 0.855
    assert eps == pytest.approx(0.855, abs=0.001)
    usual = run_forest(M, Mdot, z, config=override(DEFAULT, **{**base, "sf.efficiency": eps}))
    assert np.allclose(disc_state.stars_mass, usual["stars_mass"], rtol=2e-3)
    # where the wind empties the reservoir the little gas left is a difference of large numbers: allow 50 Msun there
    assert np.allclose(disc_state.gas_mass, usual["gas_mass"], rtol=2e-3, atol=50.0)


def test_implied_efficiency():
    M, z, gas = 1e9, 8.0, 3e7
    threshold_free = override(DEFAULT, **{"disc.enabled": True, "disc.critical_surface_density_Msun_pc2": 0.0})
    assert float(disc.implied_efficiency(threshold_free, z, M, gas)) == pytest.approx(DEFAULT.sf.efficiency, rel=1e-12)
    sk = override(DEFAULT, **SK)
    low, high = (float(disc.implied_efficiency(sk, z, M, g)) for g in (1e6, 1e9))
    assert high > low                                                         # N > 1: denser gas forms stars more efficiently


def test_schmidt_kennicutt_grid_result_is_converged_in_the_time_step():
    M, Mdot, z = history(n=300)                    # about the resolution of the test trees
    n = 4 * (len(z) - 1) + 1
    zf = np.interp(np.linspace(0, len(z) - 1, n), np.arange(len(z)), z)
    Mf = np.exp(np.interp(np.linspace(0, len(z) - 1, n), np.arange(len(z)), np.log(M[0])))[None, :]
    cfg = override(DEFAULT, **{**NO_SEEDS, **SK})
    a = run_forest(M, Mdot, z, config=cfg)["stars_mass"][0, -1]
    b = run_forest(Mf, np.maximum(np.gradient(Mf, utils.time_at_z(zf), axis=1), 0.0), zf, config=cfg)["stars_mass"][0, -1]
    assert a == pytest.approx(b, rel=0.04)         # first order in the step: about 3 percent at this resolution


def test_the_grid_integrator_warns_when_star_formation_outruns_the_step():
    M, Mdot, z = history()
    with pytest.warns(UserWarning, match="finer grid"):
        run_forest(M, Mdot, z, config=override(DEFAULT, **{**NO_SEEDS, "sf.efficiency": 300.0}))


def test_events_conserve_baryons_with_the_schmidt_kennicutt_law():
    M, Mdot, z = history()
    cfg = override(DEFAULT, **{**NO_SEEDS, **SK, "accretion.smoothing_t_dyn": 0.0, "sn.m_sn_max": 100.0, "sn.delay_distribution": "stellar_lifetimes",
                               "sn.wind_model": "momentum", "sn.f_p": 0.76})
    Ms = M[:, ::2]
    r = run_events(Ms, Mdot[:, ::2], z[::2], config=cfg, gas_mass0=1e3)
    supplied = 1e3 + (utils.Omega_b / utils.Omega_m) * (Ms[0, -1] - Ms[0, 0])
    assert r["gas_mass"][0, -1] + r["stars_mass"][0, -1] + r["ejected_mass"][0, -1] == pytest.approx(supplied, rel=1e-9)
    assert r["stars_mass"][0, -1] > 0
