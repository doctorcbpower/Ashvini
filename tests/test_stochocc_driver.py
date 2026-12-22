"""The stochocc driver: the parity gates behave, and the registry and REPRODUCE.md agree."""
import json
from pathlib import Path

import numpy as np

from papers.stochocc import registry
from papers.stochocc.parity.verify_panel import compare, main

REPO = Path(__file__).resolve().parents[1]


def _cells(ctrl, offset, n=6, seed=0):
    rng = np.random.default_rng(seed)
    return {"ctrl": [ctrl, 0.1 * ctrl], "stoch": [[ctrl * (1 + offset + 0.05 * rng.standard_normal()), 0.0] for _ in range(n)]}


def _panel(shift=0.0, ctrl_ratio=1.0, n_trees=8):
    A, S = {}, {}
    for i in range(n_trees):
        S[f"t{i}"] = {"c": _cells(100.0 + i, 0.3, seed=i)}
        A[f"t{i}"] = {"c": _cells((100.0 + i) * ctrl_ratio, 0.3 + shift, seed=100 + i)}
    return A, S


def test_matching_codes_pass():
    (row,) = compare(*_panel())
    assert row["pass_ctrl"] and row["pass_stoch"]


def test_control_offset_fails():
    (row,) = compare(*_panel(ctrl_ratio=1.01))
    assert not row["pass_ctrl"]


def test_stochastic_offset_fails():
    (row,) = compare(*_panel(shift=0.5))
    assert row["pass_ctrl"] and not row["pass_stoch"]


def test_main_exit_status(tmp_path):
    A, S = _panel()
    json.dump(A, open(tmp_path / "A_0.json", "w"))
    json.dump(S, open(tmp_path / "S_0.json", "w"))
    assert main([str(tmp_path)]) == 0
    A, S = _panel(shift=0.5)
    json.dump(A, open(tmp_path / "A_0.json", "w"))
    assert main([str(tmp_path)]) == 1


def test_every_result_set_is_in_reproduce_md():
    text = (REPO / "papers" / "stochocc" / "REPRODUCE.md").read_text()
    missing = [r["id"] for r in registry.RESULT_SETS if r["id"] not in text]
    assert not missing, missing
    assert len({r["id"] for r in registry.RESULT_SETS}) == len(registry.RESULT_SETS)
    assert all(r["parity"] == "verified" or r["needs"] for r in registry.RESULT_SETS)


def test_specs_list_their_tasks():
    import json

    from papers.stochocc.run import cells
    spec = json.loads((REPO / "papers" / "stochocc" / "specs" / "presets_p1.json").read_text())
    tasks = cells(spec)
    assert len(tasks) == 86 and tasks[80]["preset"] == "linear" and tasks[80]["eps"] == "0.5,0.1"
    for f in (REPO / "papers" / "stochocc" / "specs").glob("*.json"):
        s = json.loads(f.read_text())
        assert s["name"] == f.stem and s["kind"] in ("presets", "panel") and s["n"] > 0
        if s["kind"] == "presets":
            from papers.stochocc.parity.ashvini_side import PRESETS
            assert all(c["preset"] in PRESETS for c in s["cells"])
