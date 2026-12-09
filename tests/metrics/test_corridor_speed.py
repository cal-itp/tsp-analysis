"""Corridor-wide travel time and speed, over real ECR stop visits.

The corridor is a pattern's first timepoint to its last: on ECR1188, stop 1
(Palo Alto Transit Center) to stop 80 (Daly City BART), 15 mi by
``ECR1188_MILEPOSTS``. Each trip that ran it end to end gives one travel time,
its actual departure from the first timepoint to its actual arrival at the
last, and one speed, its distance over that time.

The rules, restated here so a change to them has to be made in two places:

* **Only a trip that served both ends counts.** One that skipped (or never
  reached) the first or the last timepoint has no end to measure from or to,
  so it is not in the corridor's figures. Skips in between are ignored: the
  bus still ran the corridor, and its departure and arrival bound the run.
* **A trip that served a stop off its pattern in between is not counted**: it
  detoured, so its run is not the corridor's.
* A trip that did not run (canceled), or is not ``In service``, is not counted.
  Each bus on a trip run by several is its own trip, so neither covers the
  whole corridor.
* **The group is the clock of the bus's actual departure from the first
  timepoint**, as for segments: its day part, or with ``group_by="hour"`` its
  clock hour (0-23) for a finer look at speeds. The whole run goes there, even
  though most buses arrive in a later day part. A run after midnight keeps its
  service date but is in hour 0 to 3, by the clock.
* A pattern and group in which some bus left the first timepoint keeps its row
  even if no run was measured, with ``n_travel_times`` 0 and NaN for the rest.
* As for segments: a negative travel time is dropped; a speed over
  ``max_speed_mph`` (60 by default) drops the run; with no distance, travel
  times count unchecked and there is no speed; ``p20_speed_mph`` is the
  percentile at one minus the upper one, over the runs' speeds.

Expected values are worked out from the fixture rows, with the arithmetic in
the docstrings. The end-to-end runs, departure from stop 1 to arrival at stop
80:

    basic            4007017  07:50:04 -> 09:43:47   6823 s
                     4007019  08:09:54 -> 10:01:41   6707 s
                     4007021  08:24:26 -> 10:21:42   7036 s
                     4007023  08:39:24 -> 10:44:02   7478 s
                     4007025  08:54:51 -> 10:46:43   6712 s
    skipped_stops    4007025  08:54:51 -> 10:46:43   6712 s
                     4007027  09:09:45 -> 11:10:49   7264 s
                     4007029  09:26:34 -> 11:17:02   6628 s
    past_midnight    4007123  23:30:00 -> 01:09:08   5948 s
                     4007125  00:08:43 -> 01:48:45   6002 s
                     4007127  00:40:15 -> 02:20:23   6008 s
    two_service_dates  9/10: 7310, 7344, 8042 s; 9/11: 6609, 8116, 8230 s,
                     every one leaving between 06:09 and 06:41
"""

from __future__ import annotations

import pandas as pd
import pytest

from converters.schema import TidesTables
from tests.metrics.conftest import (
    METRES_PER_MILE,
    SCENARIOS,
    add_off_pattern_visit,
    edit_visit,
    load,
    skip_visit,
    with_distance,
)

PERIOD_NAMES = ["Owl", "Early AM", "AM Peak", "Midday", "PM Peak", "Evening"]

COLUMNS_AFTER_GROUP = [
    "travel_time_variability",
    "p80_travel_time_seconds",
    "p50_travel_time_seconds",
    "p20_travel_time_seconds",
    "p50_speed_mph",
    "p20_speed_mph",
    "distance_miles",
    "n_travel_times",
    "n_service_dates",
]
CORRIDOR_COLUMNS = [
    "pattern_id",
    "start_scheduled_stop_sequence",
    "start_stop_id",
    "end_scheduled_stop_sequence",
    "end_stop_id",
]

# 15 mi, rounded to whole metres as with_distance does
CORRIDOR_METRES = round(15 * METRES_PER_MILE)


def run(tables: TidesTables, **kwargs) -> pd.DataFrame:
    from metrics import calculate_corridor_speed

    return calculate_corridor_speed(tables, **kwargs)


def mph(metres: float, seconds: float) -> float:
    return metres / seconds * 3600 / METRES_PER_MILE


def row(frame: pd.DataFrame, group, pattern: str = "ECR1188") -> pd.Series:
    column = "departure_hour" if "departure_hour" in frame.columns else "time_period"
    rows = frame.loc[(frame["pattern_id"] == pattern) & (frame[column] == group)]
    assert len(rows) == 1, f"{pattern} {group} has {len(rows)} rows"
    return rows.iloc[0]


class TestOutputFormat:
    def test_schema_by_day_part(self, corridor_speed):
        assert list(corridor_speed.columns) == (
            CORRIDOR_COLUMNS + ["time_period"] + COLUMNS_AFTER_GROUP
        )

    def test_schema_by_hour(self):
        result = run(load("basic"), group_by="hour")
        assert list(result.columns) == (
            CORRIDOR_COLUMNS + ["departure_hour"] + COLUMNS_AFTER_GROUP
        )
        assert result["departure_hour"].dtype.kind == "i"

    def test_dtypes(self, corridor_speed):
        frame = corridor_speed
        for column in ["pattern_id", "start_stop_id", "end_stop_id"]:
            assert pd.api.types.is_string_dtype(frame[column]), column
        for column in ["start_scheduled_stop_sequence", "end_scheduled_stop_sequence"]:
            assert frame[column].dtype.kind == "i", column
        for column in COLUMNS_AFTER_GROUP[:-2]:
            assert frame[column].dtype.kind == "f", column
        assert frame["n_travel_times"].dtype.kind == "i"
        assert frame["n_service_dates"].dtype.kind == "i"

    def test_time_period_is_ordered_by_the_clock(self, corridor_speed):
        period = corridor_speed["time_period"]
        assert isinstance(period.dtype, pd.CategoricalDtype)
        assert period.cat.ordered
        assert list(period.cat.categories) == PERIOD_NAMES

    @pytest.mark.parametrize("scenario", SCENARIOS)
    @pytest.mark.parametrize("group_by", ["time_period", "hour"])
    def test_one_row_per_pattern_and_group(self, tables, group_by):
        result = run(tables, group_by=group_by)
        group = "departure_hour" if group_by == "hour" else "time_period"
        assert not result.duplicated(["pattern_id", group]).any()
        ordered = result.sort_values(["pattern_id", group]).reset_index(drop=True)
        pd.testing.assert_frame_equal(result, ordered)

    def test_an_unknown_grouping_is_refused(self):
        with pytest.raises(ValueError, match="group_by"):
            run(load("basic"), group_by="trips")


class TestTheCorridor:
    def test_runs_from_the_first_timepoint_to_the_last(self, corridor_speed):
        """ECR1188: stop 1 (332014) to stop 80 (347082)."""
        corridor = row(corridor_speed, "AM Peak")
        assert corridor["start_scheduled_stop_sequence"] == 1
        assert corridor["start_stop_id"] == "332014"
        assert corridor["end_scheduled_stop_sequence"] == 80
        assert corridor["end_stop_id"] == "347082"

    def test_basic(self, corridor_speed):
        """All five left stop 1 in AM Peak:

            sorted   6707, 6712, 6823, 7036, 7478
            p80      position 3.2: 7036 + 0.2 * (7478 - 7036) = 7124.4
            p50      6823
            p20      position 0.8: 6707 + 0.8 * (6712 - 6707) = 6711
        """
        corridor = row(corridor_speed, "AM Peak")

        assert corridor["n_travel_times"] == 5
        assert corridor["p80_travel_time_seconds"] == pytest.approx(7124.4)
        assert corridor["p50_travel_time_seconds"] == 6823.0
        assert corridor["p20_travel_time_seconds"] == pytest.approx(6711)
        assert corridor["travel_time_variability"] == pytest.approx(7124.4 / 6711)
        assert corridor["n_service_dates"] == 1

    def test_a_run_is_not_split_across_day_parts(self, corridor_speed):
        """4007019, 4007021, 4007023 and 4007025 reach stop 80 after 10:00
        (Midday), but left in AM Peak: Midday has no row."""
        assert list(corridor_speed["time_period"].astype(str)) == ["AM Peak"]

    def test_speeds(self):
        """15 mi in 6707 to 7478 s:

            speeds   54000 / t mph, sorted 7.221, 7.675, 7.914, 8.045, 8.051
            p50      7.914  (54000 / 6823)
            p20      position 0.8: 7.221 + 0.8 * (7.675 - 7.221) = 7.584
        """
        corridor = row(run(with_distance(load("basic"))), "AM Peak")

        assert corridor["p50_speed_mph"] == pytest.approx(mph(CORRIDOR_METRES, 6823))
        assert corridor["p20_speed_mph"] == pytest.approx(
            mph(CORRIDOR_METRES, 7478)
            + 0.8 * (mph(CORRIDOR_METRES, 7036) - mph(CORRIDOR_METRES, 7478))
        )
        assert corridor["distance_miles"] == pytest.approx(15, rel=1e-4)

    def test_with_no_distance_there_is_no_speed(self, corridor_speed):
        corridor = row(corridor_speed, "AM Peak")
        assert corridor["n_travel_times"] == 5
        assert pd.isna(corridor["p50_speed_mph"])
        assert pd.isna(corridor["p20_speed_mph"])
        assert pd.isna(corridor["distance_miles"])

    def test_the_speed_percentile_follows_the_upper_one(self):
        result = run(
            with_distance(load("basic")), upper_percentile=0.9, lower_percentile=0.1
        )
        assert {"p90_travel_time_seconds", "p50_travel_time_seconds",
                "p10_travel_time_seconds", "p50_speed_mph",
                "p10_speed_mph"} <= set(result.columns)


class TestByHour:
    def test_basic(self):
        """4007017 left stop 1 at 07:50:04, the other four between 08:09 and
        08:55.

            hour 7   6823 alone
            hour 8   sorted 6707, 6712, 7036, 7478; p50 (6712 + 7036) / 2 = 6874
        """
        result = run(load("basic"), group_by="hour")

        assert list(result["departure_hour"]) == [7, 8]
        assert row(result, 7)["n_travel_times"] == 1
        assert row(result, 7)["p50_travel_time_seconds"] == 6823.0
        assert row(result, 8)["n_travel_times"] == 4
        assert row(result, 8)["p50_travel_time_seconds"] == pytest.approx(6874)

    @pytest.mark.parametrize("scenario", ["past_midnight"])
    def test_after_midnight_is_the_early_hours_of_the_clock(self, tables):
        """Service date 9/7: 4007123 left at 23:30:00, 4007125 and 4007127 at
        00:08:43 and 00:40:15 on 9/8. By the clock they are hours 23 and 0,
        sorted as numbers; the service date stays 9/7 (one date counted)."""
        result = run(tables, group_by="hour")

        assert list(result["departure_hour"]) == [0, 23]
        assert row(result, 23)["n_travel_times"] == 1
        assert row(result, 0)["n_travel_times"] == 2
        assert set(result["n_service_dates"]) == {1}

    @pytest.mark.parametrize("scenario", SCENARIOS)
    def test_hours_add_up_to_day_parts(self, tables):
        by_hour = run(tables, group_by="hour")
        by_part = run(tables)
        assert by_hour["n_travel_times"].sum() == by_part["n_travel_times"].sum()


class TestWhichRunsCount:
    @pytest.mark.parametrize("scenario", ["skipped_stops"])
    def test_a_skip_in_between_is_ignored(self, corridor_speed):
        """4007027 skipped timepoint 45 but served both ends: its 7264 s counts.

            sorted   6628, 6712, 7264
            p80      position 1.6: 6712 + 0.6 * (7264 - 6712) = 7043.2
            p50      6712
        """
        corridor = row(corridor_speed, "AM Peak")

        assert corridor["n_travel_times"] == 3
        assert corridor["p80_travel_time_seconds"] == pytest.approx(7043.2)
        assert corridor["p50_travel_time_seconds"] == 6712.0

    def test_a_skip_at_the_last_timepoint_leaves_the_run_out(self):
        """4007025 passes stop 80 without stopping: it has no arrival.

            left     6707, 6823, 7036, 7478; p50 (6823 + 7036) / 2 = 6929.5
        """
        corridor = row(run(skip_visit(load("basic"), "4007025", 80)), "AM Peak")

        assert corridor["n_travel_times"] == 4
        assert corridor["p50_travel_time_seconds"] == pytest.approx(6929.5)

    def test_a_skip_at_the_first_timepoint_leaves_the_run_out(self):
        """4007017 passes stop 1 without stopping: it has no departure, and
        so no day part either. AM Peak holds the other four.

            left     6707, 6712, 7036, 7478; p50 (6712 + 7036) / 2 = 6874
        """
        corridor = row(run(skip_visit(load("basic"), "4007017", 1)), "AM Peak")

        assert corridor["n_travel_times"] == 4
        assert corridor["p50_travel_time_seconds"] == pytest.approx(6874)

    def test_a_detour_off_the_pattern_leaves_the_run_out(self):
        """4007017 served stop 999999, off ECR1188, between stops 60 and 61.

            left     6707, 6712, 7036, 7478; p50 6874
        """
        tables = add_off_pattern_visit(load("basic"), "4007017", 60, "09:12:00")
        corridor = row(run(tables), "AM Peak")

        assert corridor["n_travel_times"] == 4
        assert corridor["p50_travel_time_seconds"] == pytest.approx(6874)

    @pytest.mark.parametrize(
        "after, clock", [(0, "07:40:00"), (80, "09:50:00")], ids=["before", "after"]
    )
    def test_off_the_pattern_outside_the_corridor_changes_nothing(self, after, clock):
        tables = add_off_pattern_visit(load("basic"), "4007017", after, clock)
        pd.testing.assert_frame_equal(run(tables), run(load("basic")))

    @pytest.mark.parametrize("scenario", ["multi_vehicle"])
    def test_no_bus_ran_the_whole_corridor(self, corridor_speed):
        """ECR1189, stop 1 to stop 82. Bus 804 left stop 1 at 06:03:13 and
        stopped at 20; 4001012 and bus 814 began at 15 and 23. Nobody ran it
        end to end, but 804 left the start in Early AM, so that row stays."""
        corridor = row(corridor_speed, "Early AM", pattern="SamTrans232:ECR1189")

        assert corridor["start_scheduled_stop_sequence"] == 1
        assert corridor["end_scheduled_stop_sequence"] == 82
        assert corridor["n_travel_times"] == 0
        assert corridor[COLUMNS_AFTER_GROUP[:-2]].isna().all()
        assert len(corridor_speed) == 1

    @pytest.mark.parametrize("scenario", ["canceled_trip"])
    def test_a_canceled_trip_ran_nothing(self, corridor_speed):
        """basic less 4007021 (7036 s).

            left     6707, 6712, 6823, 7478; p50 (6712 + 6823) / 2 = 6767.5
        """
        corridor = row(corridor_speed, "AM Peak")

        assert corridor["n_travel_times"] == 4
        assert corridor["p50_travel_time_seconds"] == pytest.approx(6767.5)

    def test_only_in_service_trips_count(self):
        """basic with 4007025 deadheading: 6707, 6823, 7036, 7478 left."""
        tables = load("basic")
        trips = tables.trips_performed.copy()
        trips.loc[trips["trip_id_performed"] == "4007025", "trip_type"] = "Deadhead"

        corridor = row(run(TidesTables(tables.stop_visits, trips)), "AM Peak")

        assert corridor["n_travel_times"] == 4
        assert corridor["p50_travel_time_seconds"] == pytest.approx((6823 + 7036) / 2)

    @pytest.mark.parametrize("scenario", ["past_midnight"])
    def test_a_run_goes_to_the_day_part_it_left_in(self, corridor_speed):
        """4007123 left at 23:30:00 (Evening) and arrived at 01:09:08; the other
        two left after midnight (Owl)."""
        assert row(corridor_speed, "Evening")["n_travel_times"] == 1
        assert row(corridor_speed, "Evening")["p50_travel_time_seconds"] == 5948.0
        assert row(corridor_speed, "Owl")["n_travel_times"] == 2
        assert row(corridor_speed, "Owl")["p50_travel_time_seconds"] == pytest.approx(6005)

    @pytest.mark.parametrize("scenario", ["two_service_dates"])
    def test_service_dates_are_pooled(self, corridor_speed):
        """Six runs, not three, all Early AM.

            sorted   6609, 7310, 7344, 8042, 8116, 8230
            p50      (7344 + 8042) / 2 = 7693
        """
        corridor = row(corridor_speed, "Early AM")

        assert corridor["n_travel_times"] == 6
        assert corridor["n_service_dates"] == 2
        assert corridor["p50_travel_time_seconds"] == pytest.approx(7693)


class TestDroppedRuns:
    @pytest.mark.parametrize("scenario", ["negative_travel_time"])
    def test_a_negative_segment_in_between_does_not_matter(self, corridor_speed):
        """negative_travel_time moved one arrival at stop 8; the corridor reads
        only stops 1 and 80, so it is basic's."""
        pd.testing.assert_frame_equal(corridor_speed, run(load("basic")))

    def test_a_negative_run_is_dropped(self):
        """4007017 'reaches' stop 80 at 07:40:00, before it left stop 1 at
        07:50:04. The other four are left: p50 6874."""
        tables = edit_visit(
            load("basic"),
            "4007017",
            80,
            actual_arrival_time=pd.Timestamp("2025-09-07 07:40:00"),
        )
        corridor = row(run(tables), "AM Peak")

        assert corridor["n_travel_times"] == 4
        assert corridor["p50_travel_time_seconds"] == pytest.approx(6874)

    def test_too_fast_is_dropped(self):
        """Stop 80 put 200 mi out: every run would be over 95 mph. All are
        errors; the row stays (the buses left), with nothing measured."""
        mileposts = {1: 0, 8: 2, 21: 4.5, 30: 6, 45: 9, 53: 10.5, 61: 12, 68: 13.5, 80: 200}
        corridor = row(run(with_distance(load("basic"), mileposts)), "AM Peak")

        assert corridor["n_travel_times"] == 0
        assert pd.isna(corridor["p50_travel_time_seconds"])
        assert pd.isna(corridor["p50_speed_mph"])

    def test_the_limit_is_a_parameter(self):
        """At 8 mph, the two runs over it go: 6707 s (8.051 mph) and 6712 s
        (8.045 mph). 6823, 7036 and 7478 s are left."""
        corridor = row(
            run(with_distance(load("basic")), max_speed_mph=8), "AM Peak"
        )

        assert corridor["n_travel_times"] == 3
        assert corridor["p50_travel_time_seconds"] == 7036.0

    def test_a_run_with_no_distance_is_kept_unchecked(self):
        """4007017's distance at stop 2 is unknown, so its corridor distance is
        too: its 6823 s counts, and the speeds are the other four's."""
        tables = edit_visit(with_distance(load("basic")), "4007017", 2, distance=pd.NA)
        corridor = row(run(tables), "AM Peak")

        assert corridor["n_travel_times"] == 5
        assert corridor["p50_speed_mph"] == pytest.approx(
            (mph(CORRIDOR_METRES, 6712) + mph(CORRIDOR_METRES, 7036)) / 2
        )
