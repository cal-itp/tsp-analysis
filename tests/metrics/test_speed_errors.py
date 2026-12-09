"""Speed errors per trip: how many of a trip's segment speeds were too fast.

A speed over ``max_speed_mph`` (60 by default) is treated as an error, and the
segment's travel time and speed are dropped from the variability table (see
``test_travel_time_variability.py``, ``TestErrorSpeed``). This table is what
the notebook reports to show how much was dropped, and where.

The rules, restated here so a change to them has to be made in two places:

* One row per trip that ran (``service_date``, ``trip_id_performed``,
  ``pattern_id``); a canceled trip ran nothing and has no row. Only
  ``In service`` trips.
* ``n_speeds`` counts the trip's segments with a speed that could be checked:
  both ends served, a travel time of 0 or more, a distance, and no detour off
  the pattern in between. ``n_error_speeds`` counts those over the limit (a
  zero travel time is one), and ``proportion_error_speeds`` is one over the
  other, NaN when ``n_speeds`` is 0.
* Segments are the variability table's: timepoint to timepoint, or with
  ``between="stops"`` stop to stop.
"""

from __future__ import annotations

import pandas as pd
import pytest

from tests.metrics.conftest import (
    STOP_8_AT_10_MILES,
    add_off_pattern_visit,
    edit_visit,
    load,
    with_distance,
)

EXPECTED_COLUMNS = [
    "service_date",
    "trip_id_performed",
    "pattern_id",
    "n_speeds",
    "n_error_speeds",
    "proportion_error_speeds",
]


def run(tables, **kwargs) -> pd.DataFrame:
    from metrics import count_speed_errors

    return count_speed_errors(tables, **kwargs)


def by_trip(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.set_index("trip_id_performed")


class TestOutputFormat:
    def test_schema(self):
        result = run(with_distance(load("basic")))
        assert list(result.columns) == EXPECTED_COLUMNS
        assert result["n_speeds"].dtype.kind == "i"
        assert result["n_error_speeds"].dtype.kind == "i"
        assert result["proportion_error_speeds"].dtype.kind == "f"

    def test_one_row_per_trip(self):
        result = run(with_distance(load("basic")))
        assert sorted(result["trip_id_performed"]) == [
            "4007017", "4007019", "4007021", "4007023", "4007025",
        ]
        assert set(result["pattern_id"]) == {"ECR1188"}


class TestCounts:
    def test_basic_has_no_errors(self):
        """Every timepoint served by all five trips, every speed under 15 mph:
        8 segments each, none over."""
        result = by_trip(run(with_distance(load("basic"))))

        assert set(result["n_speeds"]) == {8}
        assert set(result["n_error_speeds"]) == {0}
        assert set(result["proportion_error_speeds"]) == {0.0}

    def test_each_trip_counts_its_own_errors(self):
        """Stop 8 put 10 mi from stop 1: 4007021 (64.1 mph) and 4007023
        (60.6 mph) are over 60 there, and nowhere else."""
        result = by_trip(run(with_distance(load("basic"), STOP_8_AT_10_MILES)))

        assert result.loc["4007021", "n_error_speeds"] == 1
        assert result.loc["4007023", "n_error_speeds"] == 1
        assert result.loc["4007021", "proportion_error_speeds"] == pytest.approx(1 / 8)
        for trip_id in ["4007017", "4007019", "4007025"]:
            assert result.loc[trip_id, "n_error_speeds"] == 0
        assert set(result["n_speeds"]) == {8}

    def test_the_limit_is_a_parameter(self):
        """At 50 mph, 4007019 (58.7) and 4007025 (53.9) are over too."""
        result = by_trip(
            run(with_distance(load("basic"), STOP_8_AT_10_MILES), max_speed_mph=50)
        )
        assert result["n_error_speeds"].sum() == 4

    def test_a_zero_travel_time_is_an_error(self):
        tables = with_distance(
            edit_visit(
                load("basic"),
                "4007019",
                8,
                actual_arrival_time=pd.Timestamp("2025-09-07 08:09:54"),
            )
        )
        result = by_trip(run(tables))

        assert result.loc["4007019", "n_error_speeds"] == 1
        assert result.loc["4007019", "n_speeds"] == 8


class TestWhatCannotBeChecked:
    @pytest.mark.parametrize("scenario", ["skipped_stops"])
    def test_skipped_timepoints(self, tables):
        """4007027 skipped timepoint 45, so of its 8 segments the two touching
        45 have no travel time and no speed: 6 left."""
        result = by_trip(run(with_distance(tables)))

        assert result.loc["4007027", "n_speeds"] == 6
        assert result.loc["4007025", "n_speeds"] == 8

    def test_no_distance(self):
        """4007019's distance at stop 8 is unknown: that segment cannot be
        checked, the other 7 can."""
        tables = edit_visit(with_distance(load("basic")), "4007019", 8, distance=pd.NA)
        assert by_trip(run(tables)).loc["4007019", "n_speeds"] == 7

    def test_no_distance_at_all(self):
        """Converted before distance: every trip has a row, nothing checked."""
        result = run(load("basic"))

        assert len(result) == 5
        assert set(result["n_speeds"]) == {0}
        assert result["proportion_error_speeds"].isna().all()

    def test_a_detour_off_the_pattern(self):
        """4007017 served stop 999999, off the pattern, between 60 and 61: the
        segment from 53 to 61 is not the corridor's, so not checked."""
        tables = with_distance(
            add_off_pattern_visit(load("basic"), "4007017", 60, "09:12:00")
        )
        assert by_trip(run(tables)).loc["4007017", "n_speeds"] == 7

    @pytest.mark.parametrize("scenario", ["canceled_trip"])
    def test_a_canceled_trip_has_no_row(self, tables):
        result = run(with_distance(tables))
        assert "4007021" not in set(result["trip_id_performed"])
        assert len(result) == 4


class TestStopToStop:
    def test_counts_stop_segments(self):
        """basic, stop to stop: a trip's speeds are its pairs of consecutive
        pattern stops both served. 4007017 has 17 such pairs; every speed is
        under 30 mph."""
        result = by_trip(run(with_distance(load("basic")), between="stops"))

        assert result.loc["4007017", "n_speeds"] == 17
        assert result["n_error_speeds"].sum() == 0

    def test_matches_the_variability_tables_segments(self):
        """Every checked speed is one of the variability table's travel
        times, and every travel time there was checked."""
        from metrics import calculate_travel_time_variability

        tables = with_distance(load("basic"))
        for between in ["timepoints", "stops"]:
            errors = run(tables, between=between)
            table = calculate_travel_time_variability(tables, between=between)
            assert errors["n_speeds"].sum() == table["n_travel_times"].sum()

