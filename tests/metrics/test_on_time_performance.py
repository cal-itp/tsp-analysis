"""On-time performance, over real ECR stop visits.

Ported from ``subtasks/other_metrics/tests/test_on_time_performance.py``, with
the grain moved onto TIDES (a stop on a pattern is ``pattern_id`` and
``scheduled_stop_sequence``).

The rule, restated here so a change to it has to be made in two places:

* The deviation is a bus's ``actual_arrival_time`` at a timepoint less its
  ``schedule_arrival_time``, in seconds, late positive. Departure is never
  read: a bus can be held at a timepoint, or stand at the end of the line.
* Every timepoint counts except the pattern's first, where arrival is the end
  of the bus's layover. A timepoint visit with no scheduled arrival is not
  counted at all.
* A skipped timepoint has no arrival, so it is neither on time nor off it: it
  counts in ``n_scheduled_visits`` but not in ``n_timepoint_arrivals``, and
  every percentile and proportion is over the arrivals alone. A stop or day
  part whose scheduled visits were all skipped still gets a row, with
  ``n_timepoint_arrivals`` 0 and NaN for everything measured.
* **Early** is 60 s or more ahead of schedule, **late** 300 s or more behind,
  **not on time** either. Both thresholds are inclusive. Per stop,
  proportions are of the timepoint's arrivals.
* **The pooled table weighs every timepoint evenly.** Each arrival is weighted
  by one over the arrivals at its timepoint in that day part, so a pooled
  proportion is the average of the per-stop proportions, and a timepoint most
  buses skipped counts as much as one every bus served. The pooled
  percentiles use the same weights (below). ``n_timepoint_arrivals`` and
  ``n_scheduled_visits`` stay plain counts.
* The day part is the clock hour of the **scheduled** arrival, so a late bus
  is judged in the day part it was due in. Travel time and expected wait use
  other clocks (see README.md, "Day parts").
* Only ``In service`` trips count.

Expected values are worked out from the fixture rows, with the arithmetic in
the docstrings. Percentiles are linear: over n sorted values, percentile q sits
at position q * (n - 1). Pooled, the values carry weights w; sorted, value k
sits at position (S_k - w_k) / (S_n - w_n), where S_k is the weight of values 1
to k, and q is interpolated between positions. With equal weights that is the
plain rule.
"""

from __future__ import annotations

import pandas as pd
import pytest

from converters.schema import TidesTables
from tests.metrics.conftest import SCENARIOS, load

ECR1188_TIMEPOINTS = [1, 8, 21, 30, 45, 53, 61, 68, 80]
FIRST_TIMEPOINT = 1
ECR1188_SCENARIOS = [name for name in SCENARIOS if name != "multi_vehicle"]

STOP_COLUMNS = [
    "pattern_id",
    "scheduled_stop_sequence",
    "stop_id",
    "time_period",
    "n_timepoint_arrivals",
    "n_scheduled_visits",
    "p50_absolute_deviation_seconds",
    "p80_absolute_deviation_seconds",
    "proportion_early",
    "proportion_late",
    "proportion_not_on_time",
    "schedule_adherence",
]

PERIOD_COLUMNS = [
    "pattern_id",
    "time_period",
    "n_timepoint_arrivals",
    "n_scheduled_visits",
    "p50_absolute_deviation_seconds",
    "p80_absolute_deviation_seconds",
    "proportion_early",
    "proportion_late",
    "proportion_not_on_time",
    "schedule_adherence",
]

# what a row with no arrivals cannot report
MEASURED_COLUMNS = PERIOD_COLUMNS[4:]

# thresholds: 8 trips arriving 60 and 61 s early, 300 and 301 s late, and 4 on
# time, at each of the 8 timepoints after the first (see README.md). Per stop:
#     sorted |deviation|  0, 0, 0, 0, 60, 61, 300, 301
#     p50  position 3.5: (0 + 60) / 2                 =  30.0
#     p80  position 5.6: 61 + 0.6 * (300 - 61)        = 204.4
THRESHOLD_BY_STOP = {
    "n_timepoint_arrivals": 8,
    "n_scheduled_visits": 8,
    "p50_absolute_deviation_seconds": 30.0,
    "p80_absolute_deviation_seconds": 204.4,
    "proportion_early": 2 / 8,
    "proportion_late": 2 / 8,
    "proportion_not_on_time": 4 / 8,
    "schedule_adherence": 1 - 4 / 8,
}
# pooled over 64 arrivals: 32 zeros, then 8 each of 60, 61, 300, 301
#     p50  position 31.5: (0 + 60) / 2                =  30.0
#     p80  position 50.4: values 50 and 51 are both 300 = 300.0
THRESHOLD_POOLED = {
    **THRESHOLD_BY_STOP,
    "n_timepoint_arrivals": 64,
    "n_scheduled_visits": 64,
    "p80_absolute_deviation_seconds": 300.0,
}


def run(tables: TidesTables, **kwargs):
    from metrics import calculate_on_time_performance

    return calculate_on_time_performance(tables, **kwargs)


@pytest.fixture
def by_stop(on_time_performance) -> pd.DataFrame:
    return on_time_performance.by_stop


@pytest.fixture
def by_period(on_time_performance) -> pd.DataFrame:
    return on_time_performance.by_period


def rows_for(frame: pd.DataFrame, **filters) -> pd.DataFrame:
    for column, value in filters.items():
        frame = frame.loc[frame[column] == value]
    return frame


def one_row(frame: pd.DataFrame, **filters) -> pd.Series:
    matching = rows_for(frame, **filters)
    assert len(matching) == 1, f"{filters} matched {len(matching)} rows"
    return matching.iloc[0]


def assert_reports(row: pd.Series, expected: dict) -> None:
    for column, value in expected.items():
        assert row[column] == pytest.approx(value), column


class TestOutputFormat:
    def test_stop_schema(self, by_stop):
        assert list(by_stop.columns) == STOP_COLUMNS

    def test_period_schema(self, by_period):
        assert list(by_period.columns) == PERIOD_COLUMNS

    def test_it_is_a_named_pair(self, on_time_performance):
        from metrics import OnTimePerformance

        assert isinstance(on_time_performance, OnTimePerformance)

    def test_dtypes(self, by_stop, by_period):
        assert by_stop["scheduled_stop_sequence"].dtype.kind == "i"
        assert pd.api.types.is_string_dtype(by_stop["stop_id"])
        for frame in [by_stop, by_period]:
            assert pd.api.types.is_string_dtype(frame["pattern_id"])
            assert isinstance(frame["time_period"].dtype, pd.CategoricalDtype)
            assert frame["time_period"].cat.ordered
            assert frame["n_timepoint_arrivals"].dtype.kind == "i"
            assert frame["n_scheduled_visits"].dtype.kind == "i"
            for column in MEASURED_COLUMNS:
                assert frame[column].dtype.kind == "f", column


class TestTheGrain:
    @pytest.mark.parametrize("scenario", ECR1188_SCENARIOS)
    def test_every_reported_stop_is_a_timepoint_after_the_first(self, by_stop):
        reported = set(by_stop["scheduled_stop_sequence"])

        assert reported <= set(ECR1188_TIMEPOINTS) - {FIRST_TIMEPOINT}

    @pytest.mark.parametrize("scenario", SCENARIOS)
    def test_the_first_timepoint_is_never_reported(self, by_stop, tables):
        visits = tables.stop_visits
        first = visits.groupby("pattern_id")["scheduled_stop_sequence"].min()
        for pattern, sequence in first.items():
            reported = rows_for(by_stop, pattern_id=pattern)
            assert sequence not in set(reported["scheduled_stop_sequence"])

    @pytest.mark.parametrize("scenario", SCENARIOS)
    def test_one_row_per_stop_and_per_day_part(self, by_stop, by_period):
        """A row wherever a timepoint visit was scheduled, and none twice."""
        grain = ["pattern_id", "scheduled_stop_sequence", "time_period"]
        assert not by_stop.duplicated(grain).any()
        assert not by_period.duplicated(["pattern_id", "time_period"]).any()
        for frame in [by_stop, by_period]:
            assert (frame["n_scheduled_visits"] > 0).all()
            assert (frame["n_timepoint_arrivals"] <= frame["n_scheduled_visits"]).all()

    @pytest.mark.parametrize("scenario", SCENARIOS)
    def test_the_two_tables_count_the_same_visits(self, by_stop, by_period):
        for column in ["n_timepoint_arrivals", "n_scheduled_visits"]:
            assert by_stop[column].sum() == by_period[column].sum(), column

    def test_basic_counts_eight_timepoints_a_trip(self, by_period):
        """5 trips, every timepoint served, 9 timepoints less the first: 40."""
        assert by_period["n_timepoint_arrivals"].sum() == 5 * 8
        assert by_period["n_scheduled_visits"].sum() == 5 * 8

    @pytest.mark.parametrize("scenario", ["skipped_stops"])
    def test_a_skipped_timepoint_is_not_an_arrival(self, by_stop):
        """4007027 passed stop 45 without stopping: two arrivals, three visits.

        Due 09:58 (4007025, AM Peak), 10:13 (4007027, skipped) and 10:28
        (4007029), so Midday has one arrival out of two scheduled visits, and
        its proportions are of that one arrival.
        """
        at_stop = rows_for(by_stop, scheduled_stop_sequence=45)
        assert at_stop["n_timepoint_arrivals"].sum() == 2
        assert at_stop["n_scheduled_visits"].sum() == 3

        midday = one_row(at_stop, time_period="Midday")
        assert midday["n_timepoint_arrivals"] == 1
        assert midday["n_scheduled_visits"] == 2

    @pytest.mark.parametrize("scenario", ["past_midnight"])
    def test_a_timepoint_skipped_by_every_bus_reports_nan(self, by_stop, by_period):
        """All three trips passed stop 8 (333505) without stopping.

        4007123 was due at 23:39 (Evening), 4007125 and 4007127 at 00:19 and
        00:49 (Owl). Each day part keeps its row, with no arrivals and nothing
        measured. 4007123's skip is also the only timepoint visit due in
        Evening, so the pooled Evening row is empty the same way.
        """
        for period, scheduled in [("Evening", 1), ("Owl", 2)]:
            row = one_row(by_stop, scheduled_stop_sequence=8, time_period=period)
            assert row["n_timepoint_arrivals"] == 0
            assert row["n_scheduled_visits"] == scheduled
            assert row[MEASURED_COLUMNS].isna().all()

        evening = one_row(by_period, time_period="Evening")
        assert evening["n_timepoint_arrivals"] == 0
        assert evening["n_scheduled_visits"] == 1
        assert evening[MEASURED_COLUMNS].isna().all()

    def test_a_timepoint_with_no_scheduled_arrival_is_not_counted(self):
        """``basic`` with 4007017's scheduled arrival at stop 8 removed."""
        tables = load("basic")
        visits = tables.stop_visits.copy()
        at = (visits["trip_id_performed"] == "4007017") & (
            visits["scheduled_stop_sequence"] == 8
        )
        visits.loc[at, "schedule_arrival_time"] = pd.NaT

        result = run(TidesTables(visits, tables.trips_performed))

        row = one_row(result.by_stop, scheduled_stop_sequence=8)
        assert row["n_timepoint_arrivals"] == 4
        assert row["n_scheduled_visits"] == 4

    def test_only_in_service_trips_count(self):
        """``thresholds`` with 4001055 (300 s late throughout) deadheading.

        56 arrivals are left, of which 8 are late.
        """
        tables = load("thresholds")
        trips = tables.trips_performed.copy()
        trips.loc[trips["trip_id_performed"] == "4001055", "trip_type"] = "Deadhead"

        pooled = one_row(run(TidesTables(tables.stop_visits, trips)).by_period)

        assert pooled["n_timepoint_arrivals"] == 56
        assert pooled["proportion_late"] == pytest.approx(8 / 56)


class TestIdentities:
    @pytest.mark.parametrize("scenario", SCENARIOS)
    def test_not_on_time_is_early_or_late(self, by_stop, by_period):
        for frame in [by_stop, by_period]:
            pd.testing.assert_series_equal(
                frame["proportion_not_on_time"],
                frame["proportion_early"] + frame["proportion_late"],
                check_names=False,
            )

    @pytest.mark.parametrize("scenario", SCENARIOS)
    def test_adherence_is_the_complement_of_not_on_time(self, by_stop, by_period):
        for frame in [by_stop, by_period]:
            pd.testing.assert_series_equal(
                frame["schedule_adherence"],
                1 - frame["proportion_not_on_time"],
                check_names=False,
            )


class TestValues:
    def test_basic_stop_8(self, by_stop):
        """Arrivals at stop 8 (333505), all scheduled in AM Peak:

            4007017  due 08:04:00, at 08:04:03     +3
            4007019  due 08:19:00, at 08:20:07    +67
            4007021  due 08:34:00, at 08:33:48    -12
            4007023  due 08:49:00, at 08:49:18    +18
            4007025  due 09:04:00, at 09:05:59   +119

            sorted |deviation|  3, 12, 18, 67, 119
            p50  position 2.0                        = 18.0
            p80  position 3.2: 67 + 0.2 * (119 - 67) = 77.4

        None is a minute early or five minutes late.
        """
        row = one_row(by_stop, scheduled_stop_sequence=8)

        assert row["stop_id"] == "333505"
        assert row["time_period"] == "AM Peak"
        assert_reports(
            row,
            {
                "n_timepoint_arrivals": 5,
                "p50_absolute_deviation_seconds": 18.0,
                "p80_absolute_deviation_seconds": 77.4,
                "proportion_early": 0.0,
                "proportion_late": 0.0,
                "proportion_not_on_time": 0.0,
                "schedule_adherence": 1.0,
            },
        )


class TestArrivalNotDeparture:
    """arrival_not_departure: deviations in seconds, actual less scheduled.

        pattern stop        1     8    21    30    45    53    61    68    80
        4007003 arrival  -255   -18  -154  -174  -287  -113   -81  -205  -198
        4007003 depart.   -11    -1   -13   -17   -16   -13   -72   -26   -93
        4007033 arrival  -201    58   135    73   176   199   295   313   196
        4007033 depart.    19    58   168    83   189   217   317   370  1749

    4007003's timepoints 8–45 are due 06:09 to 06:56 (Early AM) and 53–80 07:04
    to 07:47 (AM Peak). 4007033's are all due 10:05 to 12:01 (Midday).
    """

    @pytest.mark.parametrize("scenario", ["arrival_not_departure"])
    def test_the_first_timepoint_is_ignored(self, by_stop):
        """Both arrived minutes early at stop 1, at the end of their layover."""
        assert FIRST_TIMEPOINT not in set(by_stop["scheduled_stop_sequence"])

    @pytest.mark.parametrize("scenario", ["arrival_not_departure"])
    def test_a_bus_held_at_its_timepoints_is_early(self, by_period):
        """4007003 arrived early, then waited for its scheduled time to leave.

            Early AM  |arrival|  18, 154, 174, 287; early 3 of 4
                      p50  (154 + 174) / 2              = 164.0
                      p80  position 2.4: 174 + 0.4 * 113 = 219.2
            AM Peak   |arrival|  81, 113, 198, 205; early 4 of 4
                      p50  (113 + 198) / 2              = 155.5
                      p80  position 2.4: 198 + 0.4 * 7   = 200.8

        By departure it would be early at 2 of 8, at stops 61 and 80.
        """
        assert_reports(
            one_row(by_period, time_period="Early AM"),
            {
                "n_timepoint_arrivals": 4,
                "p50_absolute_deviation_seconds": 164.0,
                "p80_absolute_deviation_seconds": 219.2,
                "proportion_early": 3 / 4,
                "proportion_late": 0.0,
            },
        )
        assert_reports(
            one_row(by_period, time_period="AM Peak"),
            {
                "n_timepoint_arrivals": 4,
                "p50_absolute_deviation_seconds": 155.5,
                "p80_absolute_deviation_seconds": 200.8,
                "proportion_early": 1.0,
                "proportion_late": 0.0,
            },
        )

    @pytest.mark.parametrize("scenario", ["arrival_not_departure"])
    def test_a_long_dwell_is_not_late(self, by_stop):
        """4007033 is on time by arrival at stops 61 (295 s) and 80 (196 s).

        By departure it was late at both: 317 s at 61, and 1749 s at the end of
        the line, where it stood for half an hour. At 68 it is late either way.
        """
        late = rows_for(by_stop, time_period="Midday").set_index(
            "scheduled_stop_sequence"
        )["proportion_late"]

        assert late[61] == 0.0
        assert late[80] == 0.0
        assert late[68] == 1.0

    @pytest.mark.parametrize("scenario", ["arrival_not_departure"])
    def test_midday_pools_4007033(self, by_period):
        """|arrival| 58, 73, 135, 176, 196, 199, 295, 313; late 1 of 8.

        p50  (176 + 196) / 2               = 186.0
        p80  position 5.6: 199 + 0.6 * 96  = 256.6
        """
        assert_reports(
            one_row(by_period, time_period="Midday"),
            {
                "n_timepoint_arrivals": 8,
                "p50_absolute_deviation_seconds": 186.0,
                "p80_absolute_deviation_seconds": 256.6,
                "proportion_early": 0.0,
                "proportion_late": 1 / 8,
            },
        )


class TestTheThresholds:
    """thresholds: whether the boundaries count as early and late."""

    @pytest.mark.parametrize("scenario", ["thresholds"])
    def test_every_timepoint_reports_the_same_split(self, by_stop):
        assert by_stop["scheduled_stop_sequence"].to_list() == ECR1188_TIMEPOINTS[1:]
        assert set(by_stop["time_period"]) == {"Midday"}
        for _, row in by_stop.iterrows():
            assert_reports(row, THRESHOLD_BY_STOP)

    @pytest.mark.parametrize("scenario", ["thresholds"])
    def test_exactly_on_a_threshold_is_not_on_time(self, by_period):
        """60 and 61 s early are both early; 300 and 301 s late are both late.

        A ``<`` in place of a ``<=`` would halve both proportions.
        """
        pooled = one_row(by_period, time_period="Midday")

        assert pooled["proportion_early"] == pytest.approx(2 / 8)
        assert pooled["proportion_late"] == pytest.approx(2 / 8)

    @pytest.mark.parametrize("scenario", ["thresholds"])
    def test_the_pooled_percentile_is_not_the_average_of_the_stops(self, by_period):
        """Every stop's p80 is 204.4 s; pooled over the arrivals it is 300 s.

        Every timepoint here has 8 arrivals, so the even weights are equal and
        the pooled values are the plain ones.
        """
        pooled = one_row(by_period, time_period="Midday")

        assert_reports(pooled, THRESHOLD_POOLED)

    @pytest.mark.parametrize("scenario", ["thresholds"])
    def test_the_first_timepoint_would_change_the_answer(self, by_period):
        """At stop 1, 4 of the 8 arrived 60 s or more early (left as recorded).

        Counted, early would be (16 + 4) / 72 rather than 16 / 64.
        """
        pooled = one_row(by_period, time_period="Midday")

        assert pooled["n_timepoint_arrivals"] == 64
        assert pooled["proportion_early"] != pytest.approx(20 / 72)


class TestTheClock:
    @pytest.mark.parametrize("scenario", ["past_midnight"])
    def test_the_day_part_follows_the_scheduled_arrival(self, by_stop, by_period):
        """4007123 reached stop 21 at 23:51:48 on 9/7, due 00:01:00 on 9/8.

        Late Evening by the bus, Owl by the schedule: it is counted in Owl. Every
        other timepoint arrival in the fixture is due after midnight too, so
        every arrival is in Owl; the only Evening visit was skipped (stop 8,
        see above). 17 arrivals: 4007123 at 6 timepoints, 4007125 at 5,
        4007127 at 6, out of 23 visits due in Owl (3 trips × 8, less
        4007123's at stop 8).
        """
        arrived = by_stop.loc[by_stop["n_timepoint_arrivals"] > 0]
        assert set(arrived["time_period"]) == {"Owl"}
        assert one_row(by_stop, scheduled_stop_sequence=21)[
            "n_timepoint_arrivals"
        ] == 3

        owl = one_row(by_period, time_period="Owl")
        assert owl["n_timepoint_arrivals"] == 17
        assert owl["n_scheduled_visits"] == 23


class TestEvenTimepoints:
    """The pooled table weighs each timepoint the same, however many buses
    skipped it."""

    @pytest.mark.parametrize("scenario", ["single_gap"])
    def test_a_pooled_proportion_is_the_average_of_the_stops(self, by_stop, by_period):
        """Early AM, arrivals in seconds off schedule:

            stop 8    4007003 -18, 4007005 -3     early 0 of 2
            stop 21   -154, -156                  early 2 of 2
            stop 30   -174, -84                   early 2 of 2
            stop 45   -287 (4007005 due 07:16)    early 1 of 1

            even      (0 + 1 + 1 + 1) / 4 = 0.75
            by arrival               5 / 7 = 0.714286
        """
        pooled = one_row(by_period, time_period="Early AM")
        stops = rows_for(by_stop, time_period="Early AM")

        assert pooled["n_timepoint_arrivals"] == 7
        assert pooled["proportion_early"] == pytest.approx(0.75)
        assert pooled["proportion_early"] == pytest.approx(
            stops["proportion_early"].mean()
        )

    @pytest.mark.parametrize("scenario", ["past_midnight"])
    def test_a_stop_most_buses_skipped_counts_as_much_as_any(self, by_period):
        """Owl: 17 arrivals at 7 timepoints. Stops 30 and 53 have 1 each (the
        other buses skipped them), the rest 3.

            stop   |deviation|     early (60 s or more)   weight each
            21     552, 289, 274   3 of 3                 1/3
            30     59              0 of 1                 1
            45     232, 222, 96    3 of 3                 1/3
            53     31              0 of 1                 1
            61     100, 70, 6      2 of 3                 1/3
            68     80, 66, 34      2 of 3                 1/3
            80     352, 315, 217   3 of 3                 1/3

            early  (1 + 0 + 1 + 0 + 2/3 + 2/3 + 1) / 7 = 13/21 = 0.619048
                   (by arrival it would be 13/17 = 0.764706)

        Sorted, with the running weight before each value in thirds:

            value   6  31  34  59  66  70  80  96 100 217 222 232 274 289 315 352 552
            before  0   1   4   5   8   9  10  11  12  13  14  15  16  17  18  19  20

        S_n - w_n is 20 thirds, so value k sits at (before) / 20:

            p50  position 0.5 = 10/20                  80.0
            p80  position 0.8 = 16/20                 274.0
                 (by arrival: 100 and 286)
        """
        owl = one_row(by_period, time_period="Owl")

        assert owl["n_timepoint_arrivals"] == 17
        assert owl["proportion_early"] == pytest.approx(13 / 21)
        assert owl["proportion_late"] == 0.0
        assert owl["schedule_adherence"] == pytest.approx(8 / 21)
        assert owl["p50_absolute_deviation_seconds"] == pytest.approx(80.0)
        assert owl["p80_absolute_deviation_seconds"] == pytest.approx(274.0)


class TestThresholdArguments:
    def test_a_wider_late_threshold_forgives_the_late_arrival(self):
        """arrival_not_departure's only late arrival is 313 s; 400 s clears it."""
        result = run(load("arrival_not_departure"), late_seconds=400)

        assert set(result.by_period["proportion_late"]) == {0.0}

    def test_a_wider_early_threshold_forgives_the_nearly_on_time(self):
        """Early AM's arrivals are 18, 154, 174 and 287 s early: only 287 >= 200."""
        result = run(load("arrival_not_departure"), early_seconds=200)

        early_am = one_row(result.by_period, time_period="Early AM")
        assert early_am["proportion_early"] == pytest.approx(1 / 4)

    def test_the_percentiles_name_the_columns(self):
        result = run(load("thresholds"), upper_percentile=0.9)

        for frame in [result.by_stop, result.by_period]:
            assert "p90_absolute_deviation_seconds" in frame.columns
            assert "p80_absolute_deviation_seconds" not in frame.columns


class TestCanceledTrips:
    @pytest.mark.parametrize("scenario", ["canceled_trip"])
    def test_a_canceled_trip_is_not_scheduled_anywhere(self, by_stop):
        """canceled_trip: 4007021 did not run. It is neither an arrival nor a
        skip, so over its day parts every timepoint has the four trips that
        ran, as visits and as arrivals (all five served every timepoint in
        ``basic``)."""
        per_timepoint = by_stop.groupby("scheduled_stop_sequence")[
            ["n_scheduled_visits", "n_timepoint_arrivals"]
        ].sum()
        assert (per_timepoint == 4).all().all()
