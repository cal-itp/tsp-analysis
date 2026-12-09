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

import numpy as np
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


METRES_PER_MILE = 1609.344

# round-number mileposts at ECR1188's timepoints, standing in for the shape so
# the arithmetic can be done by hand. Stops between timepoints get their share
# by interpolation on scheduled_stop_sequence
ECR1188_MILEPOSTS = {1: 0, 8: 2, 21: 4.5, 30: 6, 45: 9, 53: 10.5, 61: 12, 68: 13.5, 80: 15}

# the same, with stop 8 put 10 mi out (16093 m) and every later milepost moved
# 8 mi along with it: too far for the buses' times into stop 8
STOP_8_AT_10_MILES = {1: 0, 8: 10, 21: 12.5, 30: 14, 45: 17, 53: 18.5, 61: 20, 68: 21.5, 80: 23}


def with_distance(tables: TidesTables, mileposts: dict | None = None) -> TidesTables:
    """``tables`` with ``stop_visits.distance`` filled as the converter fills it.

    A pattern stop's place along the shape is interpolated from ``mileposts``
    ({scheduled_stop_sequence: miles}, default ``ECR1188_MILEPOSTS``) and
    rounded to whole metres. Each served visit on the pattern gets the gap from
    the previous one the trip served, so a trip's distances over a stretch sum
    to its length to the metre. As ``warehouse_gtfs.attach_distances`` has it:
    a trip's first served visit, ``Skipped`` and ``Missing`` visits, and visits
    off the pattern get none, and nor does the first visit after one off the
    pattern. Only ECR1188 trips are given distances; other patterns get none.
    """
    mileposts = mileposts or ECR1188_MILEPOSTS
    visits = tables.stop_visits.copy()
    sequences, miles = zip(*sorted(mileposts.items()))
    place = pd.Series(
        [
            round(float(np.interp(sequence, sequences, miles)) * METRES_PER_MILE)
            if pd.notna(sequence)
            else np.nan
            for sequence in visits["scheduled_stop_sequence"]
        ],
        index=visits.index,
    )

    distance = pd.Series(pd.NA, index=visits.index, dtype="Int64")
    served = visits["schedule_relationship"] == "Scheduled"
    order = visits.sort_values(["service_date", "trip_id_performed", "trip_stop_sequence"])
    for _, trip in order.loc[served].groupby(["service_date", "trip_id_performed"]):
        previous = None
        for index, visit in trip.iterrows():
            on_pattern = visit["pattern_id"] == "ECR1188" and pd.notna(
                visit["scheduled_stop_sequence"]
            )
            if not on_pattern:
                previous = None
                continue
            if previous is not None:
                distance[index] = int(place[index] - place[previous])
            previous = index
    visits["distance"] = distance
    return TidesTables(STOP_VISITS.conform(visits), tables.trips_performed.copy())


def edit_visit(tables: TidesTables, trip_id: str, sequence: int, **values) -> TidesTables:
    """``tables`` with one visit of a trip (by ``scheduled_stop_sequence``) changed."""
    visits = tables.stop_visits.copy()
    at = (visits["trip_id_performed"] == trip_id) & (
        visits["scheduled_stop_sequence"] == sequence
    )
    assert at.sum() == 1, f"{trip_id} has {at.sum()} visits at {sequence}"
    for column, value in values.items():
        visits.loc[at, column] = value
    return TidesTables(visits, tables.trips_performed.copy())


def skip_visit(tables: TidesTables, trip_id: str, sequence: int) -> TidesTables:
    """A served visit turned into a skip, as the converter writes one."""
    return edit_visit(
        tables,
        trip_id,
        sequence,
        schedule_relationship="Skipped",
        actual_arrival_time=pd.NaT,
        actual_departure_time=pd.NaT,
    )


def add_off_pattern_visit(
    tables: TidesTables, trip_id: str, after_sequence: int, at: str
) -> TidesTables:
    """A served stop off the trip's pattern, right after its visit at
    ``after_sequence`` (or before its first visit, with 0), the bus there for
    30 s from ``at`` (a clock time on its service date).

    It is written as ``attach_pattern_stops`` writes one: no
    ``scheduled_stop_sequence``, no schedule, and the trip's later visits
    renumbered after it.
    """
    visits = tables.stop_visits.copy()
    trip = visits["trip_id_performed"] == trip_id
    if after_sequence == 0:
        position = 0
    else:
        anchor = trip & (visits["scheduled_stop_sequence"] == after_sequence)
        assert anchor.sum() == 1
        position = int(visits.loc[anchor, "trip_stop_sequence"].iloc[0])
    later = trip & (visits["trip_stop_sequence"] > position)
    visits.loc[later, "trip_stop_sequence"] += 1

    template = visits.loc[trip].iloc[0]
    arrival = pd.Timestamp(f"{template['service_date']} {at}")
    row = template.copy()
    row["trip_stop_sequence"] = position + 1
    row["scheduled_stop_sequence"] = pd.NA
    row["stop_id"] = "999999"
    row["timepoint"] = pd.NA
    row["schedule_arrival_time"] = pd.NaT
    row["schedule_departure_time"] = pd.NaT
    row["actual_arrival_time"] = arrival
    row["actual_departure_time"] = arrival + pd.Timedelta(seconds=30)
    row["schedule_relationship"] = "Scheduled"
    added = pd.DataFrame([row.to_dict()]).astype(visits.dtypes.to_dict())
    visits = pd.concat([visits, added], ignore_index=True)
    return TidesTables(STOP_VISITS.conform(visits), tables.trips_performed.copy())


@pytest.fixture
def corridor_speed(tables: TidesTables) -> pd.DataFrame:
    from metrics import calculate_corridor_speed

    return calculate_corridor_speed(tables)
