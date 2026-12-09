"""Trip duration variability, over real ECR stop visits.

Ported from ``subtasks/other_metrics/tests/test_travel_time_variability.py``,
with the grain moved onto TIDES: a pattern is ``pattern_id``, a stop on it is
``scheduled_stop_sequence``, and a trip is ``(service_date, trip_id_performed)``.
Unlike the subtask, travel time is reported by day part.

The rule, restated here so a change to it has to be made in two places:

* A segment runs from one timepoint on the pattern to the next, and is
  reported at the timepoint it ends at. Its travel time is the trip's actual
  arrival there less its actual departure from the timepoint before.
* A travel time is measured only if the trip served both ends. One that
  skipped either end has no travel time on the segment; it is never bridged
  back to an earlier timepoint. A negative travel time is dropped.
  ``n_travel_times`` counts the travel times measured, so neither a skip nor a
  dropped negative is in it.
* **The day part is the clock hour of the bus's actual departure from the
  segment's first timepoint.** The metric measures the conditions a run met,
  so it goes where the run really happened: a bus leaving late runs in the
  later day part's traffic. The whole travel time goes to that day part, even
  if the bus arrives in the next: it is one observation of one bus, and half a
  run means nothing. Expected wait also follows the actual clock; on-time
  performance follows the schedule (see README.md, "Day parts").
* A trip that skipped a segment's first timepoint has no departure to place
  it by, and no travel time, so it does not appear on that segment. One that
  served the first timepoint and skipped the second is placed by its
  departure but yields no travel time; a segment and day part where that is
  all that happened keeps its row, with ``n_travel_times`` 0 and NaN
  percentiles.
* The pattern's first timepoint starts the first segment and ends none, so it
  has no row. Nor does a timepoint no trip ran a segment into.
* Only ``In service`` trips count.

Expected values are worked out from the fixture rows, with the arithmetic in
the docstrings. Percentiles are linear, as pandas computes them: over n sorted
values, percentile q sits at position q * (n - 1).
"""

from __future__ import annotations

import pandas as pd
import pytest

from converters.schema import TidesTables
from tests.metrics.conftest import SCENARIOS, load

# the 9 ECR timepoints on pattern ECR1188, and the stops they are
ECR1188_TIMEPOINTS = {
    1: "332014",
    8: "333505",
    21: "335631",
    30: "336627",
    45: "341143",
    53: "341153",
    61: "343063",
    68: "344633",
    80: "347082",
}
FIRST_TIMEPOINT = 1
# every segment ends at a timepoint after the first
ECR1188_SEGMENTS = [sequence for sequence in ECR1188_TIMEPOINTS if sequence != 1]

ECR1188_SCENARIOS = [name for name in SCENARIOS if name != "multi_vehicle"]

PERIOD_NAMES = ["Owl", "Early AM", "AM Peak", "Midday", "PM Peak", "Evening"]

GRAIN = ["pattern_id", "scheduled_stop_sequence", "time_period"]

EXPECTED_COLUMNS = [
    "pattern_id",
    "scheduled_stop_sequence",
    "stop_id",
    "time_period",
    "travel_time_variability",
    "p80_travel_time_seconds",
    "p20_travel_time_seconds",
    "n_travel_times",
    "n_service_dates",
]


def run(tables: TidesTables, **kwargs) -> pd.DataFrame:
    from metrics import calculate_travel_time_variability

    return calculate_travel_time_variability(tables, **kwargs)


def at(frame: pd.DataFrame, sequence: int, period: str) -> pd.Series:
    rows = frame.loc[
        (frame["scheduled_stop_sequence"] == sequence)
        & (frame["time_period"] == period)
    ]
    assert len(rows) == 1, f"stop {sequence} {period} has {len(rows)} rows"
    return rows.iloc[0]


def travel_times_per_segment(frame: pd.DataFrame) -> dict[int, int]:
    """Travel times measured on each segment, over every day part."""
    return frame.groupby("scheduled_stop_sequence")["n_travel_times"].sum().to_dict()


def measured_travel_times(tables: TidesTables) -> int:
    """How many travel times the rule above measures, straight off the visits.

    A trip's consecutive timepoints on its pattern, both served, arrival no
    earlier than the departure before it.
    """
    visits = tables.stop_visits
    timepoints = visits.loc[visits["timepoint"].fillna(False).astype(bool)]
    order = timepoints.groupby("pattern_id")["scheduled_stop_sequence"].apply(
        lambda sequences: sorted(set(sequences))
    )
    count = 0
    for (_, _, pattern), trip in timepoints.groupby(
        ["service_date", "trip_id_performed", "pattern_id"]
    ):
        at = trip.set_index("scheduled_stop_sequence")
        for start, end in zip(order[pattern], order[pattern][1:]):
            if start not in at.index or end not in at.index:
                continue
            if (at.loc[[start, end], "schedule_relationship"] == "Scheduled").all():
                travel = at.at[end, "actual_arrival_time"] - at.at[start, "actual_departure_time"]
                count += bool(travel >= pd.Timedelta(0))
    return count


class TestOutputFormat:
    def test_schema(self, travel_time_variability):
        assert list(travel_time_variability.columns) == EXPECTED_COLUMNS

    def test_dtypes(self, travel_time_variability):
        frame = travel_time_variability
        assert pd.api.types.is_string_dtype(frame["pattern_id"])
        assert pd.api.types.is_string_dtype(frame["stop_id"])
        assert frame["scheduled_stop_sequence"].dtype.kind == "i"
        for column in [
            "travel_time_variability",
            "p80_travel_time_seconds",
            "p20_travel_time_seconds",
        ]:
            assert frame[column].dtype.kind == "f", column
        assert frame["n_travel_times"].dtype.kind == "i"
        assert frame["n_service_dates"].dtype.kind == "i"

    def test_time_period_is_ordered_by_the_clock(self, travel_time_variability):
        period = travel_time_variability["time_period"]
        assert isinstance(period.dtype, pd.CategoricalDtype)
        assert period.cat.ordered
        assert list(period.cat.categories) == PERIOD_NAMES

    def test_index_is_reset(self, travel_time_variability):
        assert travel_time_variability.index.to_list() == list(
            range(len(travel_time_variability))
        )


class TestTheGrain:
    @pytest.mark.parametrize("scenario", SCENARIOS)
    def test_one_row_per_segment_and_day_part(self, travel_time_variability):
        assert not travel_time_variability.duplicated(GRAIN).any()

    @pytest.mark.parametrize("scenario", ["past_midnight"])
    def test_a_segment_with_no_travel_time_reports_nan(self, travel_time_variability):
        """All three trips passed stop 8 without stopping.

        4007123 left stop 1 at 23:30:00 (Evening), 4007125 and 4007127 at
        00:08:43 and 00:40:15 (Owl). The segment into stop 8 keeps a row in
        each, with no travel time and nothing measured.
        """
        for period in ["Evening", "Owl"]:
            segment = at(travel_time_variability, 8, period)
            assert segment["n_travel_times"] == 0
            assert pd.isna(segment["p80_travel_time_seconds"])
            assert pd.isna(segment["p20_travel_time_seconds"])
            assert pd.isna(segment["travel_time_variability"])

    @pytest.mark.parametrize("scenario", SCENARIOS)
    def test_nothing_measured_is_nan_not_zero(self, travel_time_variability):
        empty = travel_time_variability.loc[travel_time_variability["n_travel_times"] == 0]
        assert empty[
            ["travel_time_variability", "p80_travel_time_seconds", "p20_travel_time_seconds"]
        ].isna().all().all()

    @pytest.mark.parametrize("scenario", SCENARIOS)
    def test_sorted_along_the_line_then_by_the_clock(self, travel_time_variability):
        ordered = travel_time_variability.sort_values(GRAIN).reset_index(drop=True)
        pd.testing.assert_frame_equal(travel_time_variability, ordered)

    @pytest.mark.parametrize("scenario", ECR1188_SCENARIOS)
    def test_every_segment_ends_at_a_timepoint_after_the_first(
        self, travel_time_variability
    ):
        """The 71 stops that are not timepoints are absent, and so is stop 1."""
        assert set(travel_time_variability["pattern_id"]) == {"ECR1188"}
        assert set(travel_time_variability["scheduled_stop_sequence"]) <= set(
            ECR1188_SEGMENTS
        )

    def test_basic_reports_every_segment(self, travel_time_variability):
        assert set(travel_time_variability["scheduled_stop_sequence"]) == set(
            ECR1188_SEGMENTS
        )

    @pytest.mark.parametrize("scenario", ["past_midnight"])
    def test_a_segment_nobody_departed_has_no_row(self, travel_time_variability):
        """All three trips skipped stop 8, so none departed it.

        The segment into stop 21 has no departure to place anything by, and no
        travel time, so it has no row. The segment into stop 8 does: the buses
        left stop 1.
        """
        reported = set(travel_time_variability["scheduled_stop_sequence"])
        assert 21 not in reported
        assert 8 in reported

    @pytest.mark.parametrize("scenario", SCENARIOS)
    def test_the_first_timepoint_is_not_reported(self, travel_time_variability, tables):
        """It starts the first segment and ends none, so it has no day part.

        No metric reports at the pattern's first stop: arrival there is the end
        of the bus's layover.
        """
        visits = tables.stop_visits
        first = visits.groupby("pattern_id")["scheduled_stop_sequence"].min()
        for pattern, sequence in first.items():
            reported = travel_time_variability.loc[
                travel_time_variability["pattern_id"] == pattern
            ]
            assert sequence not in set(reported["scheduled_stop_sequence"])

    @pytest.mark.parametrize("scenario", ECR1188_SCENARIOS)
    def test_stop_id_rides_along(self, travel_time_variability):
        reported = travel_time_variability.drop_duplicates("scheduled_stop_sequence")
        stop_ids = reported.set_index("scheduled_stop_sequence")["stop_id"].to_dict()
        assert stop_ids == {sequence: ECR1188_TIMEPOINTS[sequence] for sequence in stop_ids}


class TestCounts:
    @pytest.mark.parametrize("scenario", SCENARIOS)
    def test_every_travel_time_is_counted_once(self, travel_time_variability, tables):
        assert travel_time_variability["n_travel_times"].sum() == measured_travel_times(
            tables
        )

    def test_basic_has_a_travel_time_from_every_trip_on_every_segment(
        self, travel_time_variability
    ):
        """5 trips, every timepoint served."""
        assert travel_times_per_segment(travel_time_variability) == {
            sequence: 5 for sequence in ECR1188_SEGMENTS
        }

    @pytest.mark.parametrize(
        "scenario", [name for name in SCENARIOS if name != "two_service_dates"]
    )
    def test_one_service_date(self, travel_time_variability):
        """Including ``past_midnight``, whose trips end on 9/8 by the clock.

        They are service date 9/7's trips, and are counted there.
        """
        assert set(travel_time_variability["n_service_dates"]) == {1}

    @pytest.mark.parametrize("scenario", ["two_service_dates"])
    def test_service_dates_are_pooled(self, travel_time_variability):
        """4001017, 4001019 and 4001021 on 9/10 and on 9/11: six trips, not three.

        A trip id is only unique within a service date, so the date is part of
        the trip. Both dates run the same timetable, so each day part's row
        holds trips from both.
        """
        assert set(travel_time_variability["n_service_dates"]) == {2}
        assert set(travel_times_per_segment(travel_time_variability).values()) == {6}

    @pytest.mark.parametrize("scenario", ["two_service_dates"])
    def test_no_travel_time_spans_the_night(self, travel_time_variability):
        """Pairing 9/10's departure with 9/11's arrival would take a day.

        The longest real segment here is into the last timepoint, under half an
        hour.
        """
        assert (travel_time_variability["p80_travel_time_seconds"] < 3600).all()

    @pytest.mark.parametrize("scenario", ["multi_vehicle"])
    def test_each_bus_is_a_trip(self, travel_time_variability):
        """Scheduled trip 4001014 was run by bus 804 (stops 1–20) then 814 (23–82).

        They are two performed trips, ``4001014-804`` and ``4001014-814``, each
        measured on its own stretch. The trip before, 4001012, has visits at
        stops 15–79 and skipped timepoint 37. ECR1189's timepoints are 1, 13,
        21, 29, 37, 52, 61, 75 and 82, so the travel times are:

            into 13         804                  1
            into 21         nobody: 804 stopped at 20, 4001012 began at 15
            into 29         4001012              1   (814 began at 23)
            into 37, 52     814                  1   (4001012 skipped 37)
            into 61, 75     4001012, 814         2
            into 82         814                  1
        """
        assert travel_times_per_segment(travel_time_variability) == {
            13: 1, 29: 1, 37: 1, 52: 1, 61: 2, 75: 2, 82: 1,
        }

    def test_only_in_service_trips_count(self):
        """``basic`` with its last trip, 4007025, marked as deadheading."""
        tables = load("basic")
        trips = tables.trips_performed.copy()
        trips.loc[trips["trip_id_performed"] == "4007025", "trip_type"] = "Deadhead"

        result = run(TidesTables(tables.stop_visits, trips))

        assert set(travel_times_per_segment(result).values()) == {4}


class TestValues:
    def test_basic_segment_into_stop_8(self, travel_time_variability):
        """Departure from stop 1 to arrival at stop 8, for the five trips, all
        leaving stop 1 in AM Peak:

            4007017  07:50:04 -> 08:04:03   839 s
            4007019  08:09:54 -> 08:20:07   613 s
            4007021  08:24:26 -> 08:33:48   562 s
            4007023  08:39:24 -> 08:49:18   594 s
            4007025  08:54:51 -> 09:05:59   668 s

            sorted   562, 594, 613, 668, 839
            p80      position 3.2: 668 + 0.2 * (839 - 668) = 702.2
            p20      position 0.8: 562 + 0.8 * (594 - 562) = 587.6
            ratio    702.2 / 587.6                          = 1.195031
        """
        segment = at(travel_time_variability, 8, "AM Peak")

        assert segment["n_travel_times"] == 5
        assert segment["p80_travel_time_seconds"] == pytest.approx(702.2)
        assert segment["p20_travel_time_seconds"] == pytest.approx(587.6)
        assert segment["travel_time_variability"] == pytest.approx(702.2 / 587.6)

    @pytest.mark.parametrize("scenario", SCENARIOS)
    def test_the_ratio_is_the_two_percentiles(self, travel_time_variability):
        rows = travel_time_variability.dropna(subset=["p80_travel_time_seconds"])
        pd.testing.assert_series_equal(
            rows["travel_time_variability"],
            rows["p80_travel_time_seconds"] / rows["p20_travel_time_seconds"],
            check_names=False,
        )

    @pytest.mark.parametrize("scenario", SCENARIOS)
    def test_no_percentile_is_negative(self, travel_time_variability):
        assert not (travel_time_variability["p20_travel_time_seconds"] < 0).any()


class TestDayParts:
    """basic, the segment from stop 53 to stop 61:

        trip      due to leave 53   left 53    reached 61   travel time
        4007017   09:04:00          09:03:42   09:12:53     551 s
        4007019   09:19:00          09:20:15   09:29:59     584 s
        4007021   09:34:00          09:36:28   09:47:35     667 s
        4007023   09:52:00          09:56:16   10:08:59     763 s
        4007025   10:07:00          10:08:37   10:17:56     559 s
    """

    def test_a_segment_goes_to_the_day_part_it_started_in(
        self, travel_time_variability
    ):
        """Four left stop 53 in AM Peak, 4007025 in Midday (10:08:37).

            AM Peak  sorted 551, 584, 667, 763
                     p80  position 2.4: 667 + 0.4 * (763 - 667) = 705.4
                     p20  position 0.6: 551 + 0.6 * (584 - 551) = 570.8
            Midday   559 alone
        """
        am_peak = at(travel_time_variability, 61, "AM Peak")
        midday = at(travel_time_variability, 61, "Midday")

        assert am_peak["n_travel_times"] == 4
        assert am_peak["p80_travel_time_seconds"] == pytest.approx(705.4)
        assert am_peak["p20_travel_time_seconds"] == pytest.approx(570.8)
        assert midday["n_travel_times"] == 1
        assert midday["p80_travel_time_seconds"] == 559.0

    def test_a_run_across_a_boundary_is_not_split(self, travel_time_variability):
        """4007023 left stop 53 at 09:56:16 and reached 61 at 10:08:59.

        Its 763 s is AM Peak's longest travel time (the p80 above reaches into
        it), and Midday at stop 61 holds 4007025 alone: no part of 4007023's
        run went there.
        """
        assert at(travel_time_variability, 61, "Midday")["n_travel_times"] == 1
        assert at(travel_time_variability, 61, "AM Peak")[
            "p80_travel_time_seconds"
        ] > 667

    def test_the_bus_decides_not_the_schedule(self):
        """``basic`` with the schedule at stop 53 moved across the boundary:
        4007023 due at 10:02 instead of 09:52, 4007025 at 09:59 instead of
        10:07.

        Neither bus moved. 4007023 still left at 09:56:16 and 4007025 at
        10:08:37, so stop 61 reports exactly what it did: four travel times in
        AM Peak, 4007025's alone in Midday.
        """
        tables = load("basic")
        visits = tables.stop_visits.copy()
        for trip, due in [("4007023", "10:02:00"), ("4007025", "09:59:00")]:
            at_53 = (visits["trip_id_performed"] == trip) & (
                visits["scheduled_stop_sequence"] == 53
            )
            visits.loc[at_53, "schedule_departure_time"] = pd.Timestamp(
                f"2025-09-07 {due}"
            )

        moved = run(TidesTables(visits, tables.trips_performed))
        original = run(load("basic"))

        def at_61(frame):
            return frame.loc[frame["scheduled_stop_sequence"] == 61].reset_index(
                drop=True
            )

        pd.testing.assert_frame_equal(at_61(moved), at_61(original))
        assert list(at_61(moved)["n_travel_times"]) == [4, 1]

    @pytest.mark.parametrize("scenario", ["late_departure"])
    def test_a_late_bus_counts_in_the_day_part_it_ran_in(
        self, travel_time_variability
    ):
        """late_departure, the segment from stop 30 to stop 45, on Thu 9/11:

            trip      due to leave 30   left 30    reached 45   travel time
            4001041   09:41:00          09:48:11   10:06:05     1074 s
            4001043   09:57:00          10:00:04   10:21:13     1269 s
            4001045   10:12:00          10:11:54   10:28:21      987 s

        4001043 was due in AM Peak and left 184 s late, in Midday. It ran in
        Midday's conditions, so it counts there:

            AM Peak  1074 alone
            Midday   sorted 987, 1269
                     p80  987 + 0.8 * (1269 - 987) = 1212.6
                     p20  987 + 0.2 * (1269 - 987) = 1043.4

        By the schedule it would have joined 4001041 in AM Peak instead
        (p80 1230, p20 1113), leaving 4001045 alone in Midday.
        """
        am_peak = at(travel_time_variability, 45, "AM Peak")
        midday = at(travel_time_variability, 45, "Midday")

        assert am_peak["n_travel_times"] == 1
        assert am_peak["p80_travel_time_seconds"] == 1074.0
        assert midday["n_travel_times"] == 2
        assert midday["p80_travel_time_seconds"] == pytest.approx(1212.6)
        assert midday["p20_travel_time_seconds"] == pytest.approx(1043.4)

    @pytest.mark.parametrize("scenario", ["two_service_dates"])
    def test_a_segment_can_straddle_two_day_parts_across_trips(
        self, travel_time_variability
    ):
        """Into stop 30, 4001017 and 4001019 left stop 21 before 07:00 and
        4001021 after (07:11:17 on 9/10, 07:11:11 on 9/11): 4 trips in Early
        AM, 2 in AM Peak.
        """
        assert at(travel_time_variability, 30, "Early AM")["n_travel_times"] == 4
        assert at(travel_time_variability, 30, "AM Peak")["n_travel_times"] == 2


class TestSkippedTimepoints:
    """skipped_stops: 4007027 passed stop 45 (341143) without opening its doors.

        trip      dep 30     arr 45     dep 45     arr 53
        4007025   09:40:04   09:58:51   09:59:05   10:08:24
        4007027   09:55:48   (skipped)  (skipped)  10:21:17
        4007029   10:10:44   10:23:12   10:27:41   10:36:31
    """

    @pytest.mark.parametrize("scenario", ["skipped_stops"])
    def test_into_a_skipped_timepoint_there_is_no_travel_time(
        self, travel_time_variability
    ):
        """Into stop 45, by when each left stop 30:

            AM Peak  4007025  09:40:04 -> 09:58:51   1127 s
                     4007027  skipped stop 45: no travel time
            Midday   4007029  10:10:44 -> 10:23:12    748 s
        """
        am_peak = at(travel_time_variability, 45, "AM Peak")
        midday = at(travel_time_variability, 45, "Midday")

        assert am_peak["n_travel_times"] == 1
        assert am_peak["p80_travel_time_seconds"] == 1127.0
        assert am_peak["p20_travel_time_seconds"] == 1127.0
        assert midday["n_travel_times"] == 1
        assert midday["p80_travel_time_seconds"] == 748.0

    @pytest.mark.parametrize("scenario", ["skipped_stops"])
    def test_out_of_a_skipped_timepoint_is_not_bridged(self, travel_time_variability):
        """Into stop 53, by when each left stop 45:

            AM Peak  4007025  09:59:05 -> 10:08:24    559 s
            Midday   4007029  10:27:41 -> 10:36:31    530 s

        4007027 skipped stop 45, so it has no departure there and is not on
        this segment. Reaching back to its departure from stop 30 would put a
        1529 s "segment" (09:55:48 -> 10:21:17), really two, into AM Peak.
        """
        am_peak = at(travel_time_variability, 53, "AM Peak")
        midday = at(travel_time_variability, 53, "Midday")

        assert am_peak["n_travel_times"] == 1
        assert am_peak["p80_travel_time_seconds"] == 559.0
        assert midday["n_travel_times"] == 1
        assert midday["p80_travel_time_seconds"] == 530.0
        assert midday["p20_travel_time_seconds"] == 530.0

    @pytest.mark.parametrize("scenario", ["multi_vehicle"])
    def test_a_trip_joined_partway_has_no_segment_into_its_first_timepoint(
        self, travel_time_variability
    ):
        """Bus 814 has no visit at stop 21, so it ran no segment into stop 29.

        Stop 29 is measured from 4001012 alone: it left stop 21 at 05:54:34
        (Early AM) and arrived at 06:01:43, 429 s. And 4001012 has
        no visit at stop 13, so nobody ran the segment into 21: no row.
        """
        segment = at(travel_time_variability, 29, "Early AM")

        assert segment["n_travel_times"] == 1
        assert segment["p80_travel_time_seconds"] == 429.0
        assert 21 not in set(travel_time_variability["scheduled_stop_sequence"])


class TestNegativeTravelTime:
    """negative_travel_time: ``basic`` with 4007019 reaching stop 8 at 08:09:34.

    It left stop 1 at 08:09:54, so its travel time into stop 8 is -20 s.
    """

    @pytest.mark.parametrize("scenario", ["negative_travel_time"])
    def test_it_is_dropped(self, travel_time_variability):
        """Stop 8 from the other four trips, all AM Peak:

            sorted  562, 594, 668, 839
            p80     position 2.4: 668 + 0.4 * (839 - 668) = 736.4
            p20     position 0.6: 562 + 0.6 * (594 - 562) = 581.2

        Kept, the -20 s would be the 20th percentile's floor, and the ratio would
        go negative.
        """
        segment = at(travel_time_variability, 8, "AM Peak")

        assert segment["p80_travel_time_seconds"] == pytest.approx(736.4)
        assert segment["p20_travel_time_seconds"] == pytest.approx(581.2)

    @pytest.mark.parametrize("scenario", ["negative_travel_time"])
    def test_it_is_not_counted(self, travel_time_variability):
        """Four travel times; the row is still there for the other four trips."""
        assert at(travel_time_variability, 8, "AM Peak")["n_travel_times"] == 4

    @pytest.mark.parametrize("scenario", ["negative_travel_time"])
    def test_the_next_segment_is_untouched(self, travel_time_variability):
        """Only the arrival moved, so every later segment reports what ``basic`` does."""
        original = run(load("basic"))

        def later(frame):
            return frame.loc[frame["scheduled_stop_sequence"] > 8].reset_index(drop=True)

        pd.testing.assert_frame_equal(later(travel_time_variability), later(original))


class TestPercentileArguments:
    def test_the_percentiles_name_the_columns(self):
        result = run(load("basic"), upper_percentile=0.9, lower_percentile=0.1)

        assert "p90_travel_time_seconds" in result.columns
        assert "p10_travel_time_seconds" in result.columns
        assert "p80_travel_time_seconds" not in result.columns

    def test_the_percentiles_move_the_values(self):
        """basic, stop 8 (AM Peak), over 562, 594, 613, 668, 839:

        p90  position 3.6: 668 + 0.6 * (839 - 668) = 770.6
        p10  position 0.4: 562 + 0.4 * (594 - 562) = 574.8
        """
        result = run(load("basic"), upper_percentile=0.9, lower_percentile=0.1)
        segment = at(result, 8, "AM Peak")

        assert segment["p90_travel_time_seconds"] == pytest.approx(770.6)
        assert segment["p10_travel_time_seconds"] == pytest.approx(574.8)
        assert segment["travel_time_variability"] == pytest.approx(770.6 / 574.8)

class TestStopToStop:
    """``between="stops"``: every pattern stop is a segment end, with the
    timepoint rules otherwise unchanged."""

    def test_a_segment_runs_from_the_stop_before(self):
        """basic, stop 7 to stop 8. 4007019 skipped stop 7, so it has no
        departure there and is not on the segment:

            4007017  08:02:15 -> 08:04:03   108 s
            4007021  08:31:44 -> 08:33:48   124 s
            4007023  08:47:22 -> 08:49:18   116 s
            4007025  09:03:38 -> 09:05:59   141 s

            sorted   108, 116, 124, 141
            p80      position 2.4: 124 + 0.4 * (141 - 124) = 130.8
            p20      position 0.6: 108 + 0.6 * (116 - 108) = 112.8
        """
        segment = at(run(load("basic"), between="stops"), 8, "AM Peak")

        assert segment["n_travel_times"] == 4
        assert segment["p80_travel_time_seconds"] == pytest.approx(130.8)
        assert segment["p20_travel_time_seconds"] == pytest.approx(112.8)
        assert segment["travel_time_variability"] == pytest.approx(130.8 / 112.8)

    def test_a_skip_is_not_bridged(self):
        """basic, stop 3 to stop 4. Only 4007023 and 4007025 served stop 3,
        and both skipped stop 4, so the segment has a row and no travel time.
        4007017 and 4007019 served 2 and 4 but are not bridged across 3.
        """
        segment = at(run(load("basic"), between="stops"), 4, "AM Peak")

        assert segment["n_travel_times"] == 0
        assert pd.isna(segment["travel_time_variability"])

    def test_every_stop_after_the_first_can_end_a_segment(self):
        """basic: all five trips served stops 1 and 2, so stop 2, which is not
        a timepoint, ends a segment. Stop 1 is the pattern's first and ends
        none."""
        by_stop = run(load("basic"), between="stops")
        by_timepoint = run(load("basic"))

        assert 2 in set(by_stop["scheduled_stop_sequence"])
        assert 2 not in set(by_timepoint["scheduled_stop_sequence"])
        assert 1 not in set(by_stop["scheduled_stop_sequence"])

    def test_an_unknown_choice_is_refused(self):
        with pytest.raises(ValueError, match="between"):
            run(load("basic"), between="trips")


class TestCanceledTrips:
    @pytest.mark.parametrize("scenario", ["canceled_trip"])
    def test_a_canceled_trip_has_no_travel_time(self, travel_time_variability):
        """canceled_trip: ``basic`` less 4007021, which did not run. Into stop
        8 that leaves 839, 613, 594 and 668 s:

            sorted  594, 613, 668, 839
            p80     position 2.4: 668 + 0.4 * (839 - 668) = 736.4
            p20     position 0.6: 594 + 0.6 * (613 - 594) = 605.4
        """
        segment = at(travel_time_variability, 8, "AM Peak")

        assert segment["n_travel_times"] == 4
        assert segment["p80_travel_time_seconds"] == pytest.approx(736.4)
        assert segment["p20_travel_time_seconds"] == pytest.approx(605.4)

