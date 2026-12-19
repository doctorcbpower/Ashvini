"""
One value of each constant. Physical constants and unit conversions live in ashvini/constants.py, the cosmology of the merger trees in
ashvini/cosmology.py (MENON_POWER_2024); everything else imports them. These tests fail if a module starts carrying a copy.
"""
import ast
import inspect
import pathlib
import re

import numpy as np
import pytest

from ashvini import constants as C
from ashvini import cosmology

ROOT = pathlib.Path(__file__).resolve().parents[1]
# frozen: the production calculation of the paper (docs/PRODUCTION_PROVENANCE.md records its hash); never edited, so it is
# checked against the shared values below instead of being scanned.
FROZEN = {"ashvini/reservoir_stock.py", "ashvini/reservoir_stock_premvm.py"}
SOURCES = sorted(p for d in ("ashvini", "paper_drivers") for p in (ROOT / d).rglob("*.py")
                 if str(p.relative_to(ROOT)) not in FROZEN | {"ashvini/constants.py"})

# value, as a literal would carry it, and the name to use instead
KNOWN = {"G": C.G, "c": C.c, "m_p": C.m_p, "m_H": C.m_H, "sigma_thomson": C.sigma_thomson, "k_B": C.k_B, "Gyr_s": C.Gyr_s,
         "Msun_g": C.Msun_g, "pc_cm": C.pc_cm, "kpc_cm": C.kpc_cm, "Mpc_cm": C.Mpc_cm}


def _sig_digits(literal: float) -> int:
    mantissa = re.sub(r"e.*", "", repr(literal)).replace(".", "").replace("-", "").lstrip("0").rstrip("0")
    return len(mantissa)


def _float_literals(path):
    tree = ast.parse(path.read_text())
    for n in ast.walk(tree):
        if isinstance(n, ast.Constant) and isinstance(n.value, float) and not isinstance(n.value, bool):
            yield n.lineno, n.value


def test_no_module_carries_its_own_copy_of_a_physical_constant():
    found = []
    for path in SOURCES:
        for line, v in _float_literals(path):
            if v == 0 or _sig_digits(v) < 4:       # 1e10 and 3e10 are not constants; 3.0857e21 is
                continue
            for name, ref in KNOWN.items():
                if abs(v / ref - 1.0) < 5e-3:
                    found.append(f"{path.relative_to(ROOT)}:{line}: {v!r} is constants.{name}")
    assert not found, "use ashvini.constants instead:\n  " + "\n  ".join(found)


def test_no_module_defines_a_unit_conversion_of_its_own():
    names = re.compile(r"^[A-Z][A-Z0-9_]*(_CM|_CGS|_G|_S|_KM|_ERG)$")
    found = []
    for path in SOURCES:
        for n in ast.parse(path.read_text()).body:
            if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name) and names.match(n.targets[0].id):
                if isinstance(n.value, (ast.Constant, ast.BinOp)):
                    found.append(f"{path.relative_to(ROOT)}:{n.lineno}: {n.targets[0].id}")
    assert not found, "define it in ashvini/constants.py:\n  " + "\n  ".join(found)


def test_the_free_fall_time_is_defined_once():
    from ashvini import black_holes_growth, star_formation
    assert black_holes_growth.time_freefall is star_formation.time_freefall
    from ashvini.utils import Hubble_time
    z = np.array([0.5, 5.0, 20.0])
    assert np.array_equal(star_formation.time_freefall(z), C.FREEFALL_IN_HUBBLE_TIMES * Hubble_time(z))
    from ashvini import presets
    assert presets.ASHVINI_FREEFALL_IN_HUBBLE_TIMES == C.FREEFALL_IN_HUBBLE_TIMES


def test_the_neutral_mean_molecular_weight_is_defined_once():
    from ashvini import halo
    from ashvini.processes import cooling
    assert halo.MU_NEUTRAL == C.MU_NEUTRAL == inspect.signature(cooling.cooling_halo_mass_threshold).parameters["mu"].default


def test_the_merger_tree_cosmology_is_defined_once():
    from ashvini import paper_reservoir
    from ashvini.paper_reservoir_params import PAPER_PARAMS
    m = cosmology.MENON_POWER_2024
    assert (PAPER_PARAMS.omega_m, PAPER_PARAMS.omega_lambda) == (m.omega_m, m.omega_lambda)
    assert inspect.signature(paper_reservoir.low_spin_available_fraction).parameters["H0_km_s_mpc"].default == m.H0_km_s_mpc


def test_the_frozen_production_modules_use_the_shared_values():
    # reservoir_stock.py is not edited (its hash is recorded), so its copies of the shared values are pinned here instead
    from ashvini import reservoir_stock, reservoir_stock_premvm
    m = cosmology.MENON_POWER_2024
    for mod in (reservoir_stock, reservoir_stock_premvm):
        assert inspect.signature(mod.median_specific_angular_momentum).parameters["H0_km_s_mpc"].default == m.H0_km_s_mpc
        assert (mod.OMEGA_M_FIDUCIAL, mod.OMEGA_LAMBDA_FIDUCIAL) == (m.omega_m, m.omega_lambda)
        src = inspect.getsource(mod)
        assert "67.8" in src and all(abs(float(x) - m.H0_km_s_mpc) == 0 for x in re.findall(r"\b(67\.8)\b", src))
    assert "0.141 * Hubble_time" in inspect.getsource(reservoir_stock_premvm)      # the one copy of the free-fall factor left in frozen code
    assert C.FREEFALL_IN_HUBBLE_TIMES == 0.141
