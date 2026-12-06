"""
Tests of the paper driver's provenance layer (paper_drivers.hzbh): resolved specifications, the dirty-tree rule for
production runs, and the manifest with its output hashes. None of these runs a physics model.
"""
import json
import subprocess

import pytest

from paper_drivers.hzbh.manifest import DirtyTreeError, Run, verify
from paper_drivers.hzbh.provenance import git_state, resolved_kwargs, sha256_obj
from paper_drivers.hzbh.runspec import RunSpec


def _toy(x=1.0, scale=2.0):
    """Stand-in model function: the tests need a callable with defaults, not physics."""
    return x * scale


TOY = "tests.test_hzbh_provenance:_toy"


def _git(cwd, *args):
    subprocess.run(["git", "-C", str(cwd), "-c", "user.name=t", "-c", "user.email=t@example.org", *args],
                   check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    """A small committed git repository with a watched directory 'ashvini' and an unwatched file 'notes.txt'."""
    r = tmp_path / "repo"
    (r / "ashvini").mkdir(parents=True)
    (r / "ashvini" / "m.py").write_text("x = 1\n")
    (r / "notes.txt").write_text("a\n")
    _git(r, "init", "-q")
    _git(r, "add", "-A")
    _git(r, "commit", "-q", "-m", "init")
    return r


def _spec(**kw):
    base = dict(name="toy", purpose="test", model=TOY, model_kwargs={"x": 3.0}, inputs={"masses": [1e10, 3e10]})
    base.update(kw)
    return RunSpec(**base)


# --- resolved specifications -----------------------------------------------------------------------------------------
def test_resolved_kwargs_fills_defaults_and_rejects_unknown_keys():
    assert resolved_kwargs(_toy, {"x": 5.0}) == {"x": 5.0, "scale": 2.0}
    with pytest.raises(TypeError, match="scal"):
        resolved_kwargs(_toy, {"scal": 1.0})                   # a typo must not be silently ignored


def test_spec_hash_ignores_key_order_and_follows_values():
    a = _spec(inputs={"a": 1, "b": [1, 2]})
    b = _spec(inputs={"b": [1, 2], "a": 1})
    c = _spec(inputs={"a": 2, "b": [1, 2]})
    assert a.hash() == b.hash()
    assert a.hash() != c.hash()


def test_changing_a_library_default_changes_the_spec_hash(monkeypatch):
    """The drift of eta_acc that once went unnoticed: a changed default must change the recorded specification."""
    before = _spec().hash()
    monkeypatch.setattr(_toy, "__defaults__", (1.0, 3.0))
    assert _spec().hash() != before


def test_spec_round_trips_through_json(tmp_path):
    s = _spec()
    s.to_json(tmp_path / "s.json")
    assert RunSpec.from_json(tmp_path / "s.json").hash() == s.hash()


def test_bad_spec_names_are_refused():
    with pytest.raises(ValueError):
        _spec(name="has space")
    with pytest.raises(ValueError):
        _spec(model="no_colon_here")


# --- git state and the dirty-tree rule -------------------------------------------------------------------------------
def test_git_state_sees_watched_changes_and_ignores_the_rest(repo):
    assert git_state(repo, ("ashvini",))["dirty"] is False
    (repo / "notes.txt").write_text("changed\n")                 # outside the watched path
    assert git_state(repo, ("ashvini",))["dirty"] is False
    (repo / "ashvini" / "new.py").write_text("y = 2\n")          # untracked, inside the watched path
    s = git_state(repo, ("ashvini",))
    assert s["dirty"] and [f["path"] for f in s["dirty_files"]] == ["ashvini/new.py"]
    assert s["dirty_files"][0]["sha256"]


def test_production_run_refuses_a_dirty_tree_and_names_the_files(repo, tmp_path):
    (repo / "ashvini" / "m.py").write_text("x = 99\n")
    with pytest.raises(DirtyTreeError, match="ashvini/m.py"):
        Run(_spec(), tmp_path / "out", repo_root=repo, watch=("ashvini",))
    assert not (tmp_path / "out").exists()                       # nothing was created


def test_allow_dirty_runs_are_graded_exploratory_and_record_the_files(repo, tmp_path):
    (repo / "ashvini" / "m.py").write_text("x = 99\n")
    with Run(_spec(), tmp_path / "out", allow_dirty=True, repo_root=repo, watch=("ashvini",)) as run:
        pass
    m = json.loads((run.dir / "manifest.json").read_text())
    assert m["grade"] == "exploratory" and m["allow_dirty"] is True
    assert m["ashvini"]["dirty_files"][0]["path"] == "ashvini/m.py"
    assert run.run_id.endswith("-dirty")


def test_clean_tree_gives_a_production_grade_run(repo, tmp_path):
    with Run(_spec(), tmp_path / "out", repo_root=repo, watch=("ashvini",)) as run:
        pass
    m = json.loads((run.dir / "manifest.json").read_text())
    assert m["grade"] == "production" and m["status"] == "completed"
    assert m["ashvini"]["commit"] == git_state(repo)["commit"]
    assert m["spec_sha256"] == sha256_obj(m["spec"])


def test_not_a_git_repository_is_refused_in_production(tmp_path):
    plain = tmp_path / "plain"
    plain.mkdir()
    with pytest.raises(DirtyTreeError, match="not a git repository"):
        Run(_spec(), tmp_path / "out", repo_root=plain, watch=("ashvini",))


# --- the manifest ----------------------------------------------------------------------------------------------------
def test_manifest_hashes_outputs_and_verify_detects_changes(repo, tmp_path):
    with Run(_spec(), tmp_path / "out", repo_root=repo, watch=("ashvini",)) as run:
        run.path("results.txt").write_text("42\n")
        run.add_output("results.txt")
    assert verify(run.dir) == []
    run.path("results.txt").write_text("43\n")
    assert any("results.txt" in p and "differ" in p for p in verify(run.dir))
    run.path("results.txt").unlink()
    assert any("missing" in p for p in verify(run.dir))


def test_verify_detects_an_edited_spec(repo, tmp_path):
    with Run(_spec(), tmp_path / "out", repo_root=repo, watch=("ashvini",)) as run:
        pass
    f = run.dir / "spec_resolved.json"
    d = json.loads(f.read_text())
    d["model_kwargs"]["x"] = 4.0
    f.write_text(json.dumps(d))
    assert any("spec_resolved.json" in p for p in verify(run.dir))


def test_a_failed_run_is_recorded_and_the_exception_propagates(repo, tmp_path):
    run = Run(_spec(), tmp_path / "out", repo_root=repo, watch=("ashvini",))
    with pytest.raises(ZeroDivisionError):
        with run:
            1 / 0
    m = json.loads((run.dir / "manifest.json").read_text())
    assert m["status"] == "failed" and "ZeroDivisionError" in m["error"]
    assert any("failed" in p for p in verify(run.dir))


def test_a_run_directory_is_never_reused(repo, tmp_path):
    run = Run(_spec(), tmp_path / "out", repo_root=repo, watch=("ashvini",))
    run.dir.mkdir(parents=True)                                  # as if a run with this id already existed
    with pytest.raises(FileExistsError):
        run.__enter__()
