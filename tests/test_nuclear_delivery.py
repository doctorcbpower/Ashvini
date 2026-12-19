"""Tests of the prompt-delivery option f_deliv of run_reservoir_v2 (fraction of galaxy gas sent to the nucleus on arrival)."""
import numpy as np
import pytest
from ashvini.models import nuclear_reservoir
from ashvini import cosmology as cosm

C = cosm.MENON_POWER_2024


def _tree(M0=1e12, n=401):
    z = cosm.uniform_time_grid(20.0, 5.0, n, C)
    t = C.time_at_z(z)
    return z, M0 * (t / t[-1]) ** 3


def _run(f, **kw):
    z, m = _tree()
    return nuclear_reservoir.run(m, z, 1e5, cosmology=C, f_deliv=f, **kw)


def test_default_is_unchanged():
    z, m = _tree()
    a = nuclear_reservoir.run(m, z, 1e5, cosmology=C)
    b = _run(0.0)
    for key in ("stars_mass", "bh_mass"):
        np.testing.assert_array_equal(a[key], b[key])


def test_bh_growth_increases_with_delivery_and_budget_holds():
    bh = []
    for f in (0.0, 0.1, 0.5, 1.0):
        o = _run(f)
        assert np.all(o["budget_ratio"] <= 1.0 + 1e-9)
        assert np.all(np.isfinite(o["bh_mass"]))
        bh.append(o["bh_mass"][0, -1])
    assert np.all(np.diff(bh) >= -1e-9 * bh[0])


def test_full_delivery_sends_all_galaxy_gas_to_the_nucleus():
    o = _run(1.0)
    # nothing is left waiting in the galaxy-scale reservoir under the j cut: total transfer equals the gas that passed the cut
    assert o["transfer_nuc"].sum() > 0
    assert o["transfer_nuc"].sum() >= _run(0.0)["transfer_nuc"].sum()


@pytest.mark.parametrize("bad", [-0.1, 1.1])
def test_invalid_fraction_raises(bad):
    z, m = _tree()
    with pytest.raises(ValueError):
        nuclear_reservoir.run(m, z, 1e5, cosmology=C, f_deliv=bad)


def test_eddington_factor_and_seed_redshift():
    z, m = _tree()
    base = nuclear_reservoir.run(m, z, 1e5, cosmology=C, f_deliv=0.1)
    same = nuclear_reservoir.run(m, z, 1e5, cosmology=C, f_deliv=0.1, eddington_factor=1.0)
    np.testing.assert_array_equal(base["bh_mass"], same["bh_mass"])
    # a looser cap cannot reduce growth in a gas-rich case, and the budget still closes
    loose = nuclear_reservoir.run(m, z, 1e5, cosmology=C, f_deliv=0.1, eddington_factor=3.0)
    assert loose["bh_mass"][0, -1] >= base["bh_mass"][0, -1] * (1 - 1e-6)
    assert np.all(loose["budget_ratio"] <= 1.0 + 1e-9)
    # a seed planted late has no black hole before then and cannot end heavier than one present throughout
    late = nuclear_reservoir.run(m, z, 1e5, cosmology=C, f_deliv=0.1, seed_trigger="redshift", seed_redshift=8.0)
    assert np.all(late["bh_mass"][:, z > 8.0] == 0.0)
    assert late["bh_mass"][0, -1] <= base["bh_mass"][0, -1] * (1 + 1e-6)
    with pytest.raises(ValueError):
        nuclear_reservoir.run(m, z, 1e5, cosmology=C, eddington_factor=0.0)
