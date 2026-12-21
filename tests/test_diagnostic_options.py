"""The options that reproduce stochocc's diagnostic presets: sn.lifetime_scale, events.clip_reservoir, events.linear_signed. Off by default."""
import numpy as np

from ashvini import config as cfgmod
from ashvini.main import run_events
from ashvini.integrators.samplers import SmoothSampler, StochasticSampler


def _sn(**kw):
    return cfgmod.override(None, **{"sn.delay_distribution": "stellar_lifetimes", "sn.type": "delayed", "sn.m_sn_max": 100.0,
                                    **{f"sn.{k}": v for k, v in kw.items()}})


def test_defaults_are_off():
    d = cfgmod.override(None)
    assert d.sn.lifetime_scale == 1.0 and d.events.clip_reservoir is True and d.events.linear_signed is False


def test_lifetime_scale_stretches_the_delays():
    a = SmoothSampler(_sn(), K=20, dt_emit_myr=0.0).sample(1.0, 1.0)
    b = SmoothSampler(_sn(lifetime_scale=1.15), K=20, dt_emit_myr=0.0).sample(1.0, 1.0)
    assert np.allclose(np.sort(b.t_gyr - 1.0), 1.15 * np.sort(a.t_gyr - 1.0))


def test_negative_star_formation_gives_negative_weights():
    e = StochasticSampler(_sn(), np.random.default_rng(1)).sample(1.0, -1.0e5)
    assert len(e.weight) > 0 and np.all(e.weight == -1.0)
    s = SmoothSampler(_sn(), K=10, dt_emit_myr=0.0).sample(1.0, -1.0e5)
    assert np.all(s.weight < 0)


def _run(**changes):
    z = np.linspace(14.0, 8.0, 400)
    M = (3.0e6 * np.exp(0.5 * (14.0 - z)))[None, :]
    c = cfgmod.override(None, **{"sn.wind_model": "energy", "sn.eps_fb": 1.0, "sn.type": "delayed", "sn.delay_distribution": "stellar_lifetimes",
                                 "sn.m_sn_max": 100.0, "sf.efficiency": 0.05, **changes})
    return run_events(M, np.zeros_like(M), z, config=c, gas_mass0=1.0e5, sampler="smooth", sampler_kwargs={"K": 50})


def test_clipping_keeps_the_gas_non_negative_and_the_diagnostic_does_not():
    assert _run()["gas_mass"].min() >= 0.0
    assert _run(**{"events.clip_reservoir": False})["gas_mass"].min() < 0.0


def test_linear_signed_forms_negative_stars():
    assert _run(**{"events.clip_reservoir": False})["stars_mass"].min() >= 0.0
    assert _run(**{"events.clip_reservoir": False, "events.linear_signed": True})["stars_mass"].min() < 0.0
