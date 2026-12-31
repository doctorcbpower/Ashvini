import pytest

# made with the defaults that run_params.yaml had before it took the study baseline's (ashvini/interface/presets.py)
from ashvini.interface.presets import use_legacy_defaults

use_legacy_defaults()


def pytest_addoption(parser):
    parser.addoption("--stochocc", action="store_true", default=False,
                     help="also run the tests that rerun Stochastic_Occupation live (minutes)")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--stochocc"):
        return
    skip = pytest.mark.skip(reason="rerunning Stochastic_Occupation is slow: use --stochocc")
    for item in items:
        if "stochocc" in item.keywords:
            item.add_marker(skip)
