"""Shared fixtures for the fluxnet_helpers tests.

Data-free tests always run. The data tests read one FLUXNET FULLSET csv (half-hourly or hourly):

    pytest --fluxnet-csv=/path/FLX_XX-Xxx_FLUXNET_FULLSET_HH_....csv      (or FLUXNET_TEST_CSV=...)

Use "=": with a space, pytest takes the existing csv for a test path and rejects the option.
"""
import os
from pathlib import Path

import pandas as pd
import pytest


def pytest_addoption(parser):
    parser.getgroup("fluxnet").addoption(
        "--fluxnet-csv", default=os.environ.get("FLUXNET_TEST_CSV", ""),
        help="FLUXNET FULLSET half-hourly or hourly csv used by the data tests")


@pytest.fixture(scope="session")
def csv_path(pytestconfig):
    p = pytestconfig.getoption("--fluxnet-csv")
    if not p or not os.path.exists(p):
        pytest.skip("data test: pass --fluxnet-csv=/path/to/FLUXNET_FULLSET_HH.csv (or set FLUXNET_TEST_CSV)")
    return Path(p)


@pytest.fixture(scope="session")
def raw(csv_path):
    """The csv as written (only -9999 read as missing), to compare with what read_hourly_table returns."""
    return pd.read_csv(csv_path, na_values=-9999)


@pytest.fixture(scope="session")
def table(csv_path):
    from fluxnet_helpers import fluxnet_io
    return fluxnet_io.read_hourly_table(str(csv_path))
