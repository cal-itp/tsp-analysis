"""The metric fixtures: real ECR stop visits, read back as TIDES tables.

Each directory under ``fixtures/`` holds one scenario's ``stop_visits.csv`` and
``trips_performed.csv``, copied from the converter's output (see README.md). A
test sees a scenario going in and a metric's table coming out, and nothing in
between: how a metric gets from stop visits to its table is its own business.

The metrics are imported when a fixture first runs them, not at the top of this
file. A metric that fails to import fails the tests that use it, and leaves the
rest of the suite, the converter tests included, to run.
"""

from __future__ import annotations

import functools
from pathlib import Path

import pandas as pd
import pytest

from converters.schema import (
    STOP_VISITS,
    TRIPS_PERFORMED,
    TidesTables,
    validate_tables,
)

FIXTURES = Path(__file__).parent / "fixtures"

# every scenario, picked up just by adding its directory
SCENARIOS = sorted(path.name for path in FIXTURES.iterdir() if path.is_dir())

DATETIME_COLUMNS = [
    "schedule_arrival_time",
    "schedule_departure_time",
    "actual_arrival_time",
    "actual_departure_time",
]


def _read(path: Path) -> pd.DataFrame:
    """One CSV as written by ``to_csv``: strings, with blanks as nulls."""
    frame = pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""])
    frame["service_date"] = pd.to_datetime(frame["service_date"]).dt.date
    for column in DATETIME_COLUMNS:
        if column in frame.columns:
            frame[column] = pd.to_datetime(frame[column])
    if "timepoint" in frame.columns:
        frame["timepoint"] = frame["timepoint"].map(
            {"True": True, "False": False}, na_action="ignore"
        )
    return frame


@functools.cache
def _load(scenario: str) -> TidesTables:
    directory = FIXTURES / scenario
    return validate_tables(
        TidesTables(
            STOP_VISITS.conform(_read(directory / "stop_visits.csv")),
            TRIPS_PERFORMED.conform(_read(directory / "trips_performed.csv")),
        )
    )


def load(scenario: str) -> TidesTables:
    """One scenario's tables, at TIDES dtypes.

    A fresh copy each time: a metric that quietly changed its input would
    otherwise leak into the next test.
    """
    tables = _load(scenario)
    return TidesTables(tables.stop_visits.copy(), tables.trips_performed.copy())


@pytest.fixture
def scenario() -> str:
    """Which fixture to read.

    A test picks its own with ``@pytest.mark.parametrize("scenario", [...])``,
    or runs over every one with ``SCENARIOS``.
    """
    return "basic"


@pytest.fixture
def tables(scenario: str) -> TidesTables:
    return load(scenario)


@pytest.fixture
def travel_time_variability(tables: TidesTables) -> pd.DataFrame:
    from metrics import calculate_travel_time_variability

    return calculate_travel_time_variability(tables)


@pytest.fixture
def expected_wait(tables: TidesTables) -> pd.DataFrame:
    from metrics import calculate_expected_wait

    return calculate_expected_wait(tables)


@pytest.fixture
def on_time_performance(tables: TidesTables):
    from metrics import calculate_on_time_performance

    return calculate_on_time_performance(tables)
