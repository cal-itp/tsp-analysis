"""The timepoints list, and marking stop visits with it."""

from __future__ import annotations

import datetime

import pandas as pd
import pytest

from converters.schema import (
    STOP_VISITS,
    TRIPS_PERFORMED,
    TidesTables,
    validate_tables,
)
from converters.timepoints import (
    TIMEPOINT_COLUMNS,
    attach_timepoints,
    read_timepoints,
)

SERVICE_DATE = datetime.date(2025, 9, 2)


class TestReadTimepoints:
    def test_reads_ids_as_strings(self, tmp_path):
        path = tmp_path / "timepoints.csv"
        path.write_text("pattern_id,stop_id\n4000001,347609\n4000001,332019\n")
        timepoints = read_timepoints(str(path))
        assert list(timepoints.columns) == TIMEPOINT_COLUMNS
        assert timepoints["stop_id"].tolist() == ["347609", "332019"]
        assert timepoints.dtypes.astype(str).tolist() == ["string", "string"]

    def test_keeps_only_the_two_columns_and_drops_repeats(self, tmp_path):
        # the warehouse query's review columns ride along in its output
        path = tmp_path / "timepoints.csv"
        path.write_text(
            "pattern_id,stop_id,letter,stop_name\n"
            "p1,007,A,Somewhere\n"
            "p1,007,A,Somewhere\n"
        )
        timepoints = read_timepoints(str(path))
        assert timepoints.to_dict("records") == [{"pattern_id": "p1", "stop_id": "007"}]

    def test_rejects_a_missing_column(self, tmp_path):
        path = tmp_path / "timepoints.csv"
        path.write_text("stop_id\n1\n")
        with pytest.raises(ValueError, match="pattern_id"):
            read_timepoints(str(path))

    def test_rejects_a_blank(self, tmp_path):
        path = tmp_path / "timepoints.csv"
        path.write_text("pattern_id,stop_id\np1,\n")
        with pytest.raises(ValueError, match="blank"):
            read_timepoints(str(path))


def tables_with_visits(*visits) -> TidesTables:
    """In-service TIDES tables from (trip, sequence, pattern, stop) tuples."""
    stop_visits = STOP_VISITS.conform(
        pd.DataFrame(
            [
                {
                    "service_date": SERVICE_DATE,
                    "trip_id_performed": trip_id,
                    "trip_stop_sequence": sequence,
                    "pattern_id": pattern_id,
                    "stop_id": stop_id,
                    "schedule_relationship": "Scheduled",
                }
                for trip_id, sequence, pattern_id, stop_id in visits
            ],
            columns=list(STOP_VISITS.columns),
        )
    )
    trips = stop_visits[["service_date", "trip_id_performed", "pattern_id"]]
    trips = trips.drop_duplicates(["service_date", "trip_id_performed"]).assign(
        vehicle_id="v1",
        trip_id_scheduled=lambda df: df["trip_id_performed"],
        trip_type="In service",
        schedule_relationship="Scheduled",
    )
    return TidesTables(stop_visits, TRIPS_PERFORMED.conform(trips))


# Two patterns running over the same five stops, timed at different ones --
# as a limited-stop variant and the local might be. s5 (a terminal) is timed on
# both. p9 is listed but no trip ran it.
#
#   stop   s1  s2  s3  s4  s5
#   p1      T   .   T   .   T
#   p2      .   T   .   T   T
TIMEPOINTS = pd.DataFrame(
    [
        ("p1", "s1"),
        ("p1", "s3"),
        ("p1", "s5"),
        ("p2", "s2"),
        ("p2", "s4"),
        ("p2", "s5"),
        ("p9", "s1"),
    ],
    columns=["pattern_id", "stop_id"],
).astype("string")

STOPS = ["s1", "s2", "s3", "s4", "s5"]


def timepoints_of(tables: TidesTables, trip_id: str) -> list:
    """A trip's timepoint flags, in stop order, with null as None."""
    visits = tables.stop_visits.loc[
        tables.stop_visits["trip_id_performed"] == trip_id
    ].sort_values("trip_stop_sequence")
    return [None if pd.isna(v) else bool(v) for v in visits["timepoint"]]


def timepoint_at(tables: TidesTables, trip_id: str, stop_id: str):
    visits = tables.stop_visits
    value = visits.loc[
        (visits["trip_id_performed"] == trip_id) & (visits["stop_id"] == stop_id),
        "timepoint",
    ].item()
    return None if pd.isna(value) else bool(value)


class TestAttachTimepoints:
    @pytest.fixture
    def tables(self):
        return tables_with_visits(
            # every stop on each pattern, two trips on p2
            *[("t1", i + 1, "p1", stop) for i, stop in enumerate(STOPS)],
            *[("t2", i + 1, "p2", stop) for i, stop in enumerate(STOPS)],
            *[("t3", i + 1, "p2", stop) for i, stop in enumerate(STOPS)],
            # a pattern the timepoints file says nothing about, at stops that
            # are timepoints on p1 and on p2
            ("t4", 1, "p3", "s1"),
            ("t4", 2, "p3", "s2"),
            # a trip that never matched a pattern
            ("t5", 1, None, "s1"),
        )

    @pytest.fixture
    def attached(self, tables):
        return attach_timepoints(tables, TIMEPOINTS)

    def test_result_is_valid_tides(self, attached):
        validate_tables(attached)
        assert attached.stop_visits["timepoint"].dtype == "boolean"

    def test_each_pattern_uses_its_own_timepoints(self, attached):
        assert timepoints_of(attached, "t1") == [True, False, True, False, True]
        assert timepoints_of(attached, "t2") == [False, True, False, True, True]

    @pytest.mark.parametrize(
        "stop_id, on_p1, on_p2",
        [
            ("s1", True, False),
            ("s2", False, True),
            ("s3", True, False),
            ("s4", False, True),
        ],
    )
    def test_the_same_stop_differs_by_pattern(self, attached, stop_id, on_p1, on_p2):
        # matching on stop_id alone would mark all four as timepoints on both
        assert timepoint_at(attached, "t1", stop_id) is on_p1
        assert timepoint_at(attached, "t2", stop_id) is on_p2

    def test_a_stop_timed_on_both_patterns(self, attached):
        for trip_id in ("t1", "t2", "t3"):
            assert timepoint_at(attached, trip_id, "s5") is True

    def test_every_trip_on_a_pattern_agrees(self, attached):
        assert timepoints_of(attached, "t3") == timepoints_of(attached, "t2")

    def test_unknown_for_a_pattern_the_file_does_not_cover(self, attached):
        # s1 is timed on p1 and s2 on p2; that says nothing about p3
        assert timepoints_of(attached, "t4") == [None, None]

    def test_unknown_for_a_trip_with_no_pattern(self, attached):
        assert timepoints_of(attached, "t5") == [None]

    def test_counts(self, attached):
        flags = attached.stop_visits["timepoint"]
        assert int((flags == True).sum()) == 3 + 3 + 3  # noqa: E712
        assert int((flags == False).sum()) == 2 + 2 + 2  # noqa: E712
        assert int(flags.isna().sum()) == 2 + 1

    def test_changes_nothing_else(self, tables):
        attached = attach_timepoints(tables, TIMEPOINTS)
        pd.testing.assert_frame_equal(
            attached.stop_visits.drop(columns="timepoint"),
            tables.stop_visits.drop(columns="timepoint"),
        )
        pd.testing.assert_frame_equal(attached.trips_performed, tables.trips_performed)
