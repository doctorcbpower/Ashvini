"""
Regression guards for the chi_crit/r_crit=1.0 "strict Eddington" bug
(2026-09-15; see docs/2026_paper_session_code_catalogue.md and the
ashvini_chi_crit_eddington_bug memory note). r_crit/chi_crit=1.0 does NOT
give strict Eddington-limited growth -- see
test_black_holes_growth_slimdisk.py::test_slimdisk_r_crit_equal_one_is_not_strict_eddington
for why -- so a module that claims to compute a "strict Eddington boundary" must default to a very large value instead. This test exists
so a well-intentioned but wrong "simplification" back to 1.0 cannot land silently.
"""

import inspect

from ashvini.analysis import critical_seed


def test_critical_seed_default_r_crit_is_not_one():
    default = inspect.signature(critical_seed.critical_seed).parameters["r_crit"].default
    assert default == critical_seed.STRICT_EDDINGTON_R_CRIT
    assert default >= 1e6

