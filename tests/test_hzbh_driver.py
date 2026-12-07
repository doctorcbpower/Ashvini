"""
Tests of the paper driver (paper_drivers.hzbh) against direct calls to Ashvini, on the five-halo fixture.

The central tests say that the driver adds nothing to the physics: its critical seeds are identical, bit for bit, to those of
a direct call that follows what gen_mvm_production.py does, and the revised model with its legacy switches reproduces the
frozen model through the driver exactly as it does directly (tests/test_reservoir_stock_v2.py). A committed reference pins the
revised model's smoke result and the hash of its fully resolved specification.
"""
import json
from pathlib import Path

import numpy as np
import pytest

from ashvini import reservoir_stock as frozen, utils
from ashvini.paper_reservoir import grumpy_halo_growth_rate, interpolate_tree_onto_grid
from ashvini.utils import time_at_z, z_at_time
from paper_drivers.hzbh.run import run_critical_seed
from paper_drivers.hzbh.manifest import Run
from paper_drivers.hzbh.runspec import RunSpec
from paper_drivers.hzbh.trees import load_trees, tree_key

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = {"source": "fixture", "path": "tests/fixtures/merger_trees_fixture.h5", "mass_bin": 1e10}
N_STEPS = 201                                                      # coarse grid: these tests compare code paths, not physics


def _spec(model, analysis, model_kwargs=None, n_steps=N_STEPS, name="t"):
    return RunSpec(name=name, purpose="driver test", model=model, model_kwargs=model_kwargs or {}, analysis=analysis,
                   analysis_kwargs={"n_iter": 40}, inputs={"trees": FIXTURE, "grid": {"z_start": 25.0, "z_end": 5.0, "n_steps": n_steps}})


def _drive(spec, tmp_path):
    trees = load_trees(spec.inputs["trees"])
    with Run(spec, tmp_path / "out", production=False) as run:
        run_critical_seed(run, trees)
    return np.load(run.path("results.npz")), run


FROZEN = ("ashvini.reservoir_stock:run_reservoir_stock", "ashvini.reservoir_stock:critical_seed_stock")
V2 = ("paper_drivers.hzbh.model:run", "paper_drivers.hzbh.critical_seed:critical_seed")


@pytest.fixture(scope="module")
def frozen_via_driver(tmp_path_factory):
    return _drive(_spec(*FROZEN), tmp_path_factory.mktemp("frozen"))[0]["M_crit"]


def test_driver_reproduces_a_direct_call_of_the_frozen_model_exactly(frozen_via_driver):
    hm, _, zz = utils.read_trees(str(ROOT / FIXTURE["path"]), mass_bin=FIXTURE["mass_bin"])
    tz = z_at_time(np.linspace(time_at_z(np.array([25.0]))[0], time_at_z(np.array([5.0]))[0], N_STEPS))
    Mh = interpolate_tree_onto_grid(hm, zz, tz)
    rate = grumpy_halo_growth_rate(hm, zz, tz)
    direct, *_ = frozen.critical_seed_stock(Mh, tz, n_iter=40, halo_growth_rate=rate, return_F=True)
    assert np.array_equal(frozen_via_driver, direct, equal_nan=True)


def test_revised_model_with_legacy_switches_reproduces_the_frozen_model_through_the_driver(frozen_via_driver, tmp_path):
    legacy = {"dm_nuclear": False, "inflow": "rate", "cosmology": None, "seed_trigger": "start", "cooling_T_vir_K": None}
    res, _ = _drive(_spec(*V2, model_kwargs=legacy), tmp_path)
    assert np.array_equal(res["M_crit"], frozen_via_driver, equal_nan=True)


SMOKE = {"smoke_fixture_v2_revised": "hzbh_smoke_v2_revised.json", "smoke_fixture_v2_seed_at_start": "hzbh_smoke_v2_seed_at_start.json"}


@pytest.mark.parametrize("name", list(SMOKE))
def test_revised_smoke_result_matches_the_committed_reference(tmp_path, name):
    ref = json.loads((ROOT / "tests" / "reference_outputs" / SMOKE[name]).read_text())
    spec = RunSpec.from_json(ROOT / "paper_drivers" / "hzbh" / "specs" / f"{name}.json")
    assert spec.hash() == ref["spec_sha256"], ("the resolved specification changed: a library default or fiducial parameter "
                                               "differs from the one the reference was made with")
    res, _ = _drive(spec, tmp_path)
    np.testing.assert_allclose(res["M_crit"], ref["M_crit"], rtol=1e-6)


def test_the_outputs_are_registered_and_verify(tmp_path):
    from paper_drivers.hzbh.manifest import verify
    res, run = _drive(_spec(*V2), tmp_path)
    m = json.loads((run.dir / "manifest.json").read_text())
    assert set(m["outputs"]) == {"results.npz", "summary.json", "trajectories_critical.npz"}
    assert verify(run.dir) == []


def test_the_command_line_records_the_tree_file_hash(tmp_path, capsys):
    from paper_drivers.hzbh.run import main
    spec_file = tmp_path / "spec.json"
    _spec(*V2, n_steps=61).to_json(spec_file)
    assert main([str(spec_file), "--outdir", str(tmp_path / "out"), "--exploratory"]) == 0
    run_dir = next((tmp_path / "out").iterdir())
    m = json.loads((run_dir / "manifest.json").read_text())
    assert m["notes"]["trees"]["file_sha256"] and m["notes"]["trees"]["n_trees"] == 5


# --- tree storage ----------------------------------------------------------------------------------------------------
PCH = {"source": "pch08", "M0_msun": 3e10, "n_trees": 3, "z0": 5.0, "z_max": 25.0, "m_res_msun": 1e4, "dz_grid": 0.05, "seed0": 1000}


def _fake_builder(counter):
    def build(settings):
        counter.append(1)
        return np.full((settings["n_trees"], 5), 1e10), np.linspace(25, 5, 5), np.zeros((settings["n_trees"], 3))
    return build


def test_trees_are_built_once_and_reloaded_with_their_hash_checked(tmp_path):
    calls = []
    a = load_trees(PCH, cache_dir=tmp_path, builder=_fake_builder(calls))
    b = load_trees(PCH, cache_dir=tmp_path, builder=_fake_builder(calls))
    assert len(calls) == 1 and a.info["built"] is True and b.info["built"] is False
    assert a.info["file_sha256"] == b.info["file_sha256"]
    # a stored file that has changed is refused
    npz = Path(b.info["path"])
    np.savez(npz, halo_masses=np.zeros((3, 5)), redshifts=np.zeros(5), stats=np.zeros(0))
    with pytest.raises(RuntimeError, match="altered"):
        load_trees(PCH, cache_dir=tmp_path, builder=_fake_builder(calls))


def test_tree_key_depends_on_settings_and_on_the_foraois_commit():
    k = tree_key(PCH, "abc")
    assert k == tree_key(dict(reversed(list(PCH.items()))), "abc")
    assert k != tree_key({**PCH, "seed0": 1001}, "abc")
    assert k != tree_key(PCH, "abd")


def test_unknown_tree_source_and_missing_cache_are_errors(tmp_path):
    with pytest.raises(ValueError, match="unknown tree source"):
        load_trees({"source": "zh"})
    with pytest.raises(ValueError, match="cache_dir"):
        load_trees(PCH)


def test_two_identical_runs_agree_bit_for_bit_in_content_even_though_the_npz_files_differ(tmp_path):
    spec = _spec(*V2, n_steps=61)
    _, r1 = _drive(spec, tmp_path / "a")
    _, r2 = _drive(spec, tmp_path / "b")
    m1, m2 = (json.loads((r.dir / "manifest.json").read_text()) for r in (r1, r2))
    assert m1["output_content_sha256"]["results.npz"] == m2["output_content_sha256"]["results.npz"]
    assert m1["spec_sha256"] == m2["spec_sha256"]


def test_trajectories_at_both_seeds_are_saved_and_plotted(tmp_path):
    spec = _spec(*V2, n_steps=61)
    spec.inputs["fixed_seed_msun"] = 1e5
    _, run = _drive(spec, tmp_path)
    crit, fixed = np.load(run.path("trajectories_critical.npz")), np.load(run.path("trajectories_fixed.npz"))
    assert crit["bh_mass"].shape == fixed["bh_mass"].shape == (5, 61)
    assert np.all(fixed["seed_mass"] == 1e5)
    planted = np.argmax(crit["bh_mass"] > 0.0, axis=1)                 # the seed appears after the first nuclear stars
    assert np.allclose(crit["bh_mass"][np.arange(5), planted], crit["seed_mass"], rtol=1e-12)
    from paper_drivers.hzbh.manifest import verify
    assert verify(run.dir) == []
    from paper_drivers.hzbh.plot_trajectories import plot_run
    assert plot_run(run.dir).exists()
