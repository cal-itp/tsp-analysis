"""Expected and excess wait, over real ECR stop visits.

Ported from ``subtasks/other_metrics/tests/test_expected_wait.py``, with the
grain moved onto TIDES (a stop on a pattern is ``pattern_id`` and
``scheduled_stop_sequence``) and headways built from stop visits.

The rule, restated here so a change to it has to be made in two places:

* A headway is the gap between two buses' **arrivals** at a stop, within one
  service date and pattern. A scheduled headway is the same gap in
  ``schedule_arrival_time``.
* The pattern's first stop is not reported. Arrival there is the end of the
  bus's layover, and when a bus gets there is set by recovery time and by how
  late its previous trip ran, not by how the route is running. Travel time and
  on-time performance leave it out too.
* At each stop, visits are taken in scheduled-arrival order, and every two in a
  row make a scheduled headway. A scheduled headway is measured only if both
  visits were served: a ``Skipped`` visit means nobody boarded or alighted, not
  that no bus came, so a gap across it is unknown and is not bridged.
* A trip that did not run (its visits ``Missing``: a canceled trip) stays in
  the schedule, so its scheduled headways count. No bus came, so it does not
  break a run: the measured gap runs from the bus before it to the bus after,
  and is held against the scheduled headway after the bus before.
* Within a run of served visits, the actual arrivals are paired in the order
  the buses actually came, and the scheduled ones in scheduled order. So a bus
  passing another never makes a negative headway.
* **A gap is split across day parts by the time it covers, on the clock of
  the buses' actual arrivals.** A rider turns up at a random moment and waits
  out what is left of the gap, so each day part gets the slice of the gap that
  falls in it, and the expected wait is the average remaining wait over those
  slices:

      for a gap [a, b) and its slice [s, e) in a day part,
      waiting in the slice   = ((b - s)² - (b - e)²) / 2
      expected wait          = Σ waiting / Σ (e - s)

  A gap wholly inside a day part contributes H² / 2 over H, so many gaps give
  Σ H² / (2 Σ H) and a single gap gives half of it. Scheduled gaps are split
  the same way, on the clock of the scheduled arrivals. The day part follows
  what actually ran, because the metric measures riders' time, which passes on
  the real clock. Travel time also follows the actual clock; on-time
  performance follows the schedule (see README.md, "Day parts").
* ``percent_time_excess_wait`` is the share of the day part's covered time in
  which a rider would wait longer than scheduled: the first ``max(H - S, 0)``
  seconds of each gap, against the scheduled gap S it is paired with.
* ``n_headways`` and ``n_scheduled_headways`` count the gaps with a slice in
  the day part, so a gap crossing a boundary counts in both. The headway
  statistics (mean, median, max) are of those gaps' whole lengths.
* A stop and day part with scheduled headways but none measured still gets a
  row: ``n_headways`` 0, and NaN for everything measured.
* Only ``In service`` trips count.

Expected values are worked out from the fixture rows, with the arithmetic in
the docstrings.
"""

from __future__ import annotations

import pandas as pd
import pytest

from converters.schema import TidesTables
from tests.metrics.conftest import SCENARIOS, load

# the day parts, as specified, stated independently of the implementation
EXPECTED_TIME_PERIODS = [
    ("Owl", 0, 4),
    ("Early AM", 4, 7),
    ("AM Peak", 7, 10),
    ("Midday", 10, 15),
    ("PM Peak", 15, 20),
    ("Evening", 20, 24),
]
PERIOD_NAMES = [name for name, _, _ in EXPECTED_TIME_PERIODS]

GRAIN = ["pattern_id", "scheduled_stop_sequence", "time_period"]

EXPECTED_COLUMNS = [
    "pattern_id",
    "scheduled_stop_sequence",
    "stop_id",
    "time_period",
    "n_headways",
    "n_scheduled_headways",
    "mean_rt_headway_seconds",
    "median_rt_headway_seconds",
    "max_rt_headway_seconds",
    "mean_scheduled_headway_seconds",
    "median_scheduled_headway_seconds",
    "scheduled_expected_wait_seconds",
    "rt_expected_wait_seconds",
    "excess_wait_seconds",
    "percent_time_excess_wait",
]

# what a stop and day part with no measured headway cannot report
MEASURED_COLUMNS = [
    "mean_rt_headway_seconds",
    "median_rt_headway_seconds",
    "max_rt_headway_seconds",
    "rt_expected_wait_seconds",
    "excess_wait_seconds",
    "percent_time_excess_wait",
]


def run(tables: TidesTables, **kwargs) -> pd.DataFrame:
    from metrics import calculate_expected_wait

    return calculate_expected_wait(tables, **kwargs)


def one_row(frame: pd.DataFrame, sequence: int, period: str) -> pd.Series:
    rows = frame.loc[
        (frame["scheduled_stop_sequence"] == sequence)
        & (frame["time_period"] == period)
    ]
    assert len(rows) == 1, f"stop {sequence} {period} has {len(rows)} rows"
    return rows.iloc[0]


def day_parts_touched(start: pd.Timestamp, end: pd.Timestamp) -> int:
    """How many day parts a gap [start, end) has a slice in, by the clock."""
    if start == end:
        return 1
    boundaries = [
        day + pd.Timedelta(hours=hour)
        for day in pd.date_range(start.normalize(), end.normalize())
        for _, hour, _ in EXPECTED_TIME_PERIODS
    ]
    return 1 + sum(start < boundary < end for boundary in boundaries)


def gap_slices(tables: TidesTables, touched=day_parts_touched) -> tuple[int, int]:
    """The (measured, scheduled) gap slices the rule above makes.

    Counted straight off the stop visits, to check the metric neither drops a
    gap nor counts one twice: the two counts are what ``n_headways`` and
    ``n_scheduled_headways`` must add up to.
    """
    visits = tables.stop_visits
    first = visits.groupby("pattern_id")["scheduled_stop_sequence"].transform("min")
    visits = visits.loc[visits["scheduled_stop_sequence"] != first]
    measured = scheduled = 0
    for _, at_stop in visits.groupby(
        ["service_date", "pattern_id", "scheduled_stop_sequence"]
    ):
        at_stop = at_stop.sort_values("schedule_arrival_time")
        times = list(at_stop["schedule_arrival_time"])
        scheduled += sum(map(touched, times, times[1:]))

        served = (at_stop["schedule_relationship"] == "Scheduled") & at_stop[
            "actual_arrival_time"
        ].notna()
        # a skip breaks a run of served visits; a trip that did not run does not
        breaks = ~served & (at_stop["schedule_relationship"] != "Missing")
        for _, run_ in at_stop.loc[served].groupby(breaks.cumsum()[served]):
            arrivals = sorted(run_["actual_arrival_time"])
            measured += sum(map(touched, arrivals, arrivals[1:]))
    return measured, scheduled


class TestTimePeriods:
    def test_periods_are_as_specified(self):
        from metrics import TIME_PERIODS

        assert [tuple(period) for period in TIME_PERIODS] == EXPECTED_TIME_PERIODS

    def test_every_hour_lands_in_exactly_one_period(self):
        from metrics import TIME_PERIODS

        for hour in range(24):
            matching = [name for name, start, end in TIME_PERIODS if start <= hour < end]
            assert len(matching) == 1, f"hour {hour} matched {matching}"


class TestOutputFormat:
    def test_schema(self, expected_wait):
        assert list(expected_wait.columns) == EXPECTED_COLUMNS

    def test_dtypes(self, expected_wait):
        assert pd.api.types.is_string_dtype(expected_wait["pattern_id"])
        assert pd.api.types.is_string_dtype(expected_wait["stop_id"])
        assert expected_wait["scheduled_stop_sequence"].dtype.kind == "i"
        assert expected_wait["n_headways"].dtype.kind == "i"
        assert expected_wait["n_scheduled_headways"].dtype.kind == "i"
        for column in EXPECTED_COLUMNS[6:]:
            assert expected_wait[column].dtype.kind == "f", column

    def test_time_period_is_ordered_by_the_clock(self, expected_wait):
        period = expected_wait["time_period"]
        assert isinstance(period.dtype, pd.CategoricalDtype)
        assert period.cat.ordered
        assert list(period.cat.categories) == PERIOD_NAMES

    def test_index_is_reset(self, expected_wait):
        assert expected_wait.index.to_list() == list(range(len(expected_wait)))


class TestTheGrain:
    @pytest.mark.parametrize("scenario", SCENARIOS)
    def test_one_row_per_stop_and_day_part_that_saw_service(self, expected_wait):
        """A row wherever a headway was scheduled or measured, and none twice.

        Every headway is assigned to the day parts it covers before anything is
        summed, so a report for one day part is these rows filtered on
        ``time_period``. Filtering the stop visits to a time window before
        calling the metric would not be the same: the gaps reaching across the
        window's edges would be lost.
        """
        assert not expected_wait.duplicated(GRAIN).any()
        assert (
            (expected_wait["n_headways"] > 0) | (expected_wait["n_scheduled_headways"] > 0)
        ).all()

    @pytest.mark.parametrize("scenario", SCENARIOS)
    def test_sorted_along_the_line_then_by_the_clock(self, expected_wait):
        ordered = expected_wait.sort_values(GRAIN).reset_index(drop=True)
        pd.testing.assert_frame_equal(expected_wait, ordered)

    @pytest.mark.parametrize("scenario", SCENARIOS)
    def test_the_first_stop_is_not_reported(self, expected_wait, tables):
        """Arrival at the first stop is the end of layover, not a bus coming.

        When a bus reaches the start of the line depends on its recovery time
        and on how late its previous trip ran, not on how this trip is running,
        so no metric reports there.
        """
        visits = tables.stop_visits
        first = visits.groupby("pattern_id")["scheduled_stop_sequence"].min()
        for pattern, sequence in first.items():
            reported = expected_wait.loc[expected_wait["pattern_id"] == pattern]
            assert sequence not in set(reported["scheduled_stop_sequence"])

    @pytest.mark.parametrize("scenario", SCENARIOS)
    def test_every_gap_is_counted_once_per_day_part_it_covers(
        self, expected_wait, tables
    ):
        measured, scheduled = gap_slices(tables)

        assert expected_wait["n_headways"].sum() == measured
        assert expected_wait["n_scheduled_headways"].sum() == scheduled

    @pytest.mark.parametrize("scenario", SCENARIOS)
    def test_stop_id_rides_along(self, expected_wait, tables):
        visits = tables.stop_visits
        stops = visits.drop_duplicates(["pattern_id", "scheduled_stop_sequence"])
        expected = stops.set_index(["pattern_id", "scheduled_stop_sequence"])["stop_id"]
        reported = expected_wait.set_index(["pattern_id", "scheduled_stop_sequence"])[
            "stop_id"
        ]
        assert (reported == expected.reindex(reported.index)).all()

    @pytest.mark.parametrize("scenario", ["two_service_dates"])
    def test_no_headway_pairs_across_service_dates(self, expected_wait):
        """Three trips a date make at most two headways a stop, so four in all.

        The same trip ids run on 9/10 and 9/11. A pair across the dates would
        be a day long; the longest real gap here is under an hour, and none
        reaches beyond AM Peak.
        """
        assert expected_wait["n_headways"].max() <= 4
        assert (expected_wait["max_rt_headway_seconds"].dropna() < 3600).all()

    def test_only_in_service_trips_count(self):
        """``basic`` with 4007021, the middle trip, marked as deadheading.

        At stop 8, the four gaps 964, 821, 930, 1001 s become three: 964 s, then
        821 + 930 = 1751 s from 4007019 to 4007023, then 1001 s.
        """
        # Note not relevant to Samtrans example
        tables = load("basic")
        trips = tables.trips_performed.copy()
        trips.loc[trips["trip_id_performed"] == "4007021", "trip_type"] = "Deadhead"

        row = one_row(run(TidesTables(tables.stop_visits, trips)), 8, "AM Peak")

        assert row["n_headways"] == 3
        assert row["max_rt_headway_seconds"] == 1751.0


class TestIdentities:
    @pytest.mark.parametrize("scenario", SCENARIOS)
    def test_excess_wait_is_the_difference_between_the_two_expected_waits(
        self, expected_wait
    ):
        pd.testing.assert_series_equal(
            expected_wait["excess_wait_seconds"],
            expected_wait["rt_expected_wait_seconds"]
            - expected_wait["scheduled_expected_wait_seconds"],
            check_names=False,
        )

    @pytest.mark.parametrize("scenario", SCENARIOS)
    def test_percent_time_excess_wait_is_a_proportion(self, expected_wait):
        measured = expected_wait.loc[expected_wait["n_headways"] > 0]
        assert measured["percent_time_excess_wait"].notna().all()
        assert measured["percent_time_excess_wait"].between(0.0, 1.0).all()

    @pytest.mark.parametrize("scenario", SCENARIOS)
    def test_no_wait_is_longer_than_the_longest_gap(self, expected_wait):
        """A rider waits out what is left of a gap, never more than all of it."""
        measured = expected_wait.loc[expected_wait["n_headways"] > 0]
        assert (
            measured["rt_expected_wait_seconds"] <= measured["max_rt_headway_seconds"]
        ).all()

    @pytest.mark.parametrize("scenario", SCENARIOS)
    def test_no_headway_is_negative(self, expected_wait):
        """Including ``overtaking``, where buses arrive out of scheduled order."""
        for column in [
            "mean_rt_headway_seconds",
            "median_rt_headway_seconds",
            "max_rt_headway_seconds",
            "mean_scheduled_headway_seconds",
            "rt_expected_wait_seconds",
            "scheduled_expected_wait_seconds",
        ]:
            assert (expected_wait[column].dropna() >= 0).all(), column

    @pytest.mark.parametrize("scenario", SCENARIOS)
    def test_a_day_part_with_nothing_measured_reports_nan(self, expected_wait):
        """The schedule is still reported; what was not measured is NaN, not 0."""
        unmeasured = expected_wait.loc[expected_wait["n_headways"] == 0]
        assert unmeasured[MEASURED_COLUMNS].isna().all().all()
        assert unmeasured["scheduled_expected_wait_seconds"].notna().all()


class TestValues:
    def test_basic_stop_8(self, expected_wait):
        """Arrivals at stop 8 (333505), all in AM Peak:

            trip      scheduled   actual     gap    scheduled gap
            4007017   08:04:00    08:04:03
            4007019   08:19:00    08:20:07    964   900
            4007021   08:34:00    08:33:48    821   900
            4007023   08:49:00    08:49:18    930   900
            4007025   09:04:00    09:05:59   1001   900

            n         4
            mean      (964 + 821 + 930 + 1001) / 4 = 3716 / 4         =  929.0
            median    (930 + 964) / 2                                 =  947.0
            E[W]      (964² + 821² + 930² + 1001²) / (2 * 3716)
                      = 3470238 / 7432                                =  466.931916
            scheduled 4 * 900² / (2 * 3600)                           =  450.0
            excess    466.931916 - 450                                =   16.931916
            over-long 64 + 0 + 30 + 101 = 195; share 195 / 3716       =    0.052476
        """
        row = one_row(expected_wait, 8, "AM Peak")

        assert row["stop_id"] == "333505"
        assert row["n_headways"] == 4
        assert row["n_scheduled_headways"] == 4
        assert row["mean_rt_headway_seconds"] == pytest.approx(929.0)
        assert row["median_rt_headway_seconds"] == pytest.approx(947.0)
        assert row["max_rt_headway_seconds"] == pytest.approx(1001.0)
        assert row["mean_scheduled_headway_seconds"] == pytest.approx(900.0)
        assert row["median_scheduled_headway_seconds"] == pytest.approx(900.0)
        assert row["scheduled_expected_wait_seconds"] == pytest.approx(450.0)
        assert row["rt_expected_wait_seconds"] == pytest.approx(3470238 / 7432)
        assert row["excess_wait_seconds"] == pytest.approx(16.931916, abs=1e-6)
        assert row["percent_time_excess_wait"] == pytest.approx(195 / 3716)

    @pytest.mark.parametrize("scenario", ["arrival_not_departure"])
    def test_headways_read_arrival(self, expected_wait):
        """At the last stop (80), 4007003 then 4007033, four hours apart:

                     arrival    departure
            4007003  07:43:42   07:45:27
            4007033  12:04:16   12:30:09    (stood for 26 minutes)

        By arrival the gap is 4:20:34, 15634 s. It covers 8178 s of AM Peak
        (to 10:00) and 7456 s of Midday. A rider arriving in Midday has at most
        7456 s left to wait, so

            Midday wait   7456 / 2                         = 3728.0
            AM Peak wait  (15634² - 7456²) / 2 / 8178
                          = (15634 + 7456) / 2             = 11545.0

        By departure, the Midday slice would run to 12:30:09, 9009 s, and the
        Midday wait would be 4504.5 s.
        """
        am_peak = one_row(expected_wait, 80, "AM Peak")
        midday = one_row(expected_wait, 80, "Midday")

        for row in [am_peak, midday]:
            assert row["n_headways"] == 1
            assert row["mean_rt_headway_seconds"] == 15634.0
            # scheduled arrivals 07:47:00 and 12:01:00
            assert row["mean_scheduled_headway_seconds"] == 15240.0
        assert midday["rt_expected_wait_seconds"] == pytest.approx(3728.0)
        assert am_peak["rt_expected_wait_seconds"] == pytest.approx(11545.0)


class TestSkippedVisits:
    """skipped_stops: 4007027 passed stop 45 (341143) without opening its doors.

        trip      stop 45 scheduled  actual     stop 53 scheduled  actual
        4007025   09:58:00           09:58:51   10:07:00           10:08:24
        4007027   10:13:00           (skipped)  10:22:00           10:21:17
        4007029   10:28:00           10:23:12   10:37:00           10:36:31
    """

    @pytest.mark.parametrize("scenario", ["skipped_stops"])
    def test_a_skip_leaves_its_headways_unmeasured(self, expected_wait):
        """At stop 45 the skip sits between the only two served visits.

        Neither 4007025–4007027 nor 4007027–4007029 is measured, and the gap is
        not bridged into one of 1461 s (09:58:51 to 10:23:12): nothing says no
        bus came between them. The stop still has its rows, with the schedule
        and nothing measured. The scheduled gaps are [09:58, 10:13) and
        [10:13, 10:28), so the first covers 120 s of AM Peak and 780 s of
        Midday:

            AM Peak  scheduled wait  (900 + 780) / 2                = 840.0
            Midday   scheduled wait  (780² / 2 + 900² / 2) / 1680
                                     = 1418400 / 3360               = 422.142857
        """
        am_peak = one_row(expected_wait, 45, "AM Peak")
        midday = one_row(expected_wait, 45, "Midday")

        assert am_peak["n_headways"] == 0
        assert midday["n_headways"] == 0
        assert am_peak["n_scheduled_headways"] == 1
        assert midday["n_scheduled_headways"] == 2
        for row in [am_peak, midday]:
            assert row[MEASURED_COLUMNS].isna().all()
        assert am_peak["scheduled_expected_wait_seconds"] == pytest.approx(840.0)
        assert midday["scheduled_expected_wait_seconds"] == pytest.approx(
            1418400 / 3360
        )

    @pytest.mark.parametrize("scenario", ["skipped_stops"])
    def test_the_next_timepoint_is_whole(self, expected_wait):
        """At stop 53 all three served, all in Midday:

            gaps       773 (10:08:24 to 10:21:17), 914 (to 10:36:31)
            mean       (773 + 914) / 2                          = 843.5
            E[W]       (773² + 914²) / (2 * 1687) = 1432925 / 3374 = 424.696206
            scheduled  900, 900, so a wait of 450
            over-long  0 + 14 = 14; share 14 / 1687              = 0.008299
        """
        row = one_row(expected_wait, 53, "Midday")

        assert row["n_headways"] == 2
        assert row["mean_rt_headway_seconds"] == pytest.approx(843.5)
        assert row["max_rt_headway_seconds"] == pytest.approx(914.0)
        assert row["mean_scheduled_headway_seconds"] == pytest.approx(900.0)
        assert row["rt_expected_wait_seconds"] == pytest.approx(1432925 / 3374)
        assert row["scheduled_expected_wait_seconds"] == pytest.approx(450.0)
        assert row["percent_time_excess_wait"] == pytest.approx(14 / 1687)


class TestOvertaking:
    @pytest.mark.parametrize("scenario", ["overtaking"])
    def test_buses_are_paired_in_the_order_they_came(self, expected_wait):
        """Stop 64 (343056), PM Peak. 4001091 got there before 4001089:

            trip      scheduled   actual
            4001087   16:24:21    16:22:57
            4001089   16:39:21    16:59:40
            4001091   16:56:21    16:58:00

            actual gaps, in arrival order   2103 (to 16:58:00), 100 (to 16:59:40)
            scheduled gaps                   900, 1020
            mean                             (2103 + 100) / 2 = 1101.5
            E[W]        (2103² + 100²) / (2 * 2203) = 4432609 / 4406 = 1006.039265
            scheduled   (900² + 1020²) / (2 * 1920) = 1850400 / 3840 =  481.875
            over-long   max(2103 - 900, 0) + max(100 - 1020, 0)      = 1203
            share       1203 / 2203                                   = 0.546074

        Paired in scheduled order instead, the gaps would be 2203 s and -100 s.
        """
        row = one_row(expected_wait, 64, "PM Peak")

        assert row["n_headways"] == 2
        assert row["mean_rt_headway_seconds"] == pytest.approx(1101.5)
        assert row["max_rt_headway_seconds"] == pytest.approx(2103.0)
        assert row["mean_scheduled_headway_seconds"] == pytest.approx(960.0)
        assert row["rt_expected_wait_seconds"] == pytest.approx(4432609 / 4406)
        assert row["scheduled_expected_wait_seconds"] == pytest.approx(481.875)
        assert row["percent_time_excess_wait"] == pytest.approx(1203 / 2203)


class TestTheClock:
    @pytest.mark.parametrize("scenario", ["past_midnight"])
    def test_a_gap_is_split_across_the_day_parts_it_covers(self, expected_wait):
        """Stop 21 (335631), service date 9/7:

            trip      scheduled         actual
            4007123   9/8 00:01:00      9/7 23:51:48
            4007125   9/8 00:41:00      9/8 00:36:11
            4007127   9/8 01:11:00      9/8 01:06:26

        The first gap, 23:51:48 to 00:36:11 (2663 s, paired with a scheduled
        2400 s), covers 492 s of Evening and 2171 s of Owl. The second, 1815 s
        against 1800 s, is all Owl. Both are 9/7's service.

            Evening  wait   (2663 + 2171) / 2                       = 2417.0
                     over   the first 2663 - 2400 = 263 s, all before
                            midnight; share 263 / 492               = 0.534553
                     no scheduled gap reaches Evening: both are due after
                     midnight, so there is no scheduled wait to compare
            Owl      wait   (2171² / 2 + 1815² / 2) / (2171 + 1815)
                            = 8007466 / 7972                        = 1004.448821
                     over   15 s, at the start of the second gap;
                            share 15 / 3986                         = 0.003763
                     scheduled  (2400² + 1800²) / (2 * 4200)       = 1071.428571
        """
        evening = one_row(expected_wait, 21, "Evening")
        owl = one_row(expected_wait, 21, "Owl")

        assert evening["n_headways"] == 1
        assert evening["n_scheduled_headways"] == 0
        assert evening["rt_expected_wait_seconds"] == pytest.approx(2417.0)
        assert evening["percent_time_excess_wait"] == pytest.approx(263 / 492)
        assert pd.isna(evening["scheduled_expected_wait_seconds"])

        # the first gap counts in both day parts
        assert owl["n_headways"] == 2
        assert owl["n_scheduled_headways"] == 2
        assert owl["mean_rt_headway_seconds"] == pytest.approx((2663 + 1815) / 2)
        assert owl["rt_expected_wait_seconds"] == pytest.approx(8007466 / 7972)
        assert owl["scheduled_expected_wait_seconds"] == pytest.approx(9000000 / 8400)
        assert owl["percent_time_excess_wait"] == pytest.approx(15 / 3986)

    @pytest.mark.parametrize("scenario", ["single_gap"])
    def test_a_single_gap_waits_half_of_it(self, expected_wait):
        """Two trips make at most one headway a stop.

        At stop 8, 4007003 arrived at 06:08:42 and 4007005 at 06:28:57: one
        gap of 1215 s, all in Early AM, against 1200 s scheduled. A rider
        arriving at random waits half of it, 607.5 s; the subtask, needing a
        variance, reported NaN here. The first 15 s of the gap leave a rider
        waiting longer than scheduled: share 15 / 1215.
        """
        assert expected_wait["n_headways"].max() == 1

        row = one_row(expected_wait, 8, "Early AM")
        assert row["n_headways"] == 1
        assert row["rt_expected_wait_seconds"] == pytest.approx(607.5)
        assert row["scheduled_expected_wait_seconds"] == pytest.approx(600.0)
        assert row["excess_wait_seconds"] == pytest.approx(7.5)
        assert row["percent_time_excess_wait"] == pytest.approx(15 / 1215)


class TestGapsWholeInTheDayPartTheyOpen:
    """``gap_day_part="start"``: the subtask's rule. Each gap goes whole to the
    day part of the hour it opens in, on the same clocks as splitting (actual
    arrivals for measured gaps, scheduled ones for scheduled gaps)."""

    @pytest.mark.parametrize("scenario", SCENARIOS)
    def test_every_gap_is_counted_once(self, tables):
        result = run(tables, gap_day_part="start")
        measured, scheduled = gap_slices(tables, touched=lambda start, end: 1)

        assert result["n_headways"].sum() == measured
        assert result["n_scheduled_headways"].sum() == scheduled

    def test_a_gap_across_a_boundary_stays_in_the_day_part_it_opened(self):
        """arrival_not_departure, last stop (80): 4007003 arrived 07:43:42 and
        4007033 12:04:16, a gap of 15634 s that splitting cuts at 10:00. Whole,
        it is in AM Peak, and so is its scheduled gap, 07:47:00 to 12:01:00
        (15240 s). Midday has no row at the stop.

            rt wait         15634 / 2   = 7817.0
            scheduled wait  15240 / 2   = 7620.0
        """
        result = run(load("arrival_not_departure"), gap_day_part="start")
        at_stop = result.loc[result["scheduled_stop_sequence"] == 80]

        assert at_stop["time_period"].astype(str).to_list() == ["AM Peak"]
        row = at_stop.iloc[0]
        assert row["n_headways"] == 1
        assert row["n_scheduled_headways"] == 1
        assert row["rt_expected_wait_seconds"] == pytest.approx(7817.0)
        assert row["scheduled_expected_wait_seconds"] == pytest.approx(7620.0)

    @pytest.mark.parametrize("scenario", ["basic"])
    def test_a_gap_inside_one_day_part_is_unchanged(self, tables):
        """basic stop 8: four gaps, all inside AM Peak, so both rules agree."""
        split = one_row(run(tables), 8, "AM Peak")
        start = one_row(run(tables, gap_day_part="start"), 8, "AM Peak")

        pd.testing.assert_series_equal(split, start)

    def test_an_unknown_rule_is_refused(self):
        with pytest.raises(ValueError, match="gap_day_part"):
            run(load("basic"), gap_day_part="end")


class TestCanceledTrips:
    """canceled_trip: ``basic`` with 4007021 canceled (its visits ``Missing``).

    At stop 8, scheduled every 15 minutes:

        trip      scheduled   actual
        4007017   08:04:00    08:04:03
        4007019   08:19:00    08:20:07
        4007021   08:34:00    (did not run)
        4007023   08:49:00    08:49:18
        4007025   09:04:00    09:05:59
    """

    @pytest.mark.parametrize("scenario", ["canceled_trip"])
    def test_the_schedule_keeps_the_canceled_trip(self, expected_wait):
        """Four scheduled gaps of 900 s, as in ``basic``: 4 * 900² / (2 * 3600) = 450."""
        row = one_row(expected_wait, 8, "AM Peak")

        assert row["n_scheduled_headways"] == 4
        assert row["scheduled_expected_wait_seconds"] == pytest.approx(450.0)

    @pytest.mark.parametrize("scenario", ["canceled_trip"])
    def test_the_gap_runs_across_the_canceled_trip(self, expected_wait):
        """No bus came at 08:34, so 4007019's gap runs to 4007023: 08:20:07 to
        08:49:18, 1751 s, held against 4007019's own scheduled headway, 900 s.

            gaps      964, 1751, 1001   (against 900 each)
            E[W]      (964² + 1751² + 1001²) / (2 * 3716)
                      = 4997298 / 7432                    = 672.402853
            excess    672.402853 - 450                    = 222.402853
            over-long 64 + 851 + 101 = 1016; share 1016 / 3716
        """
        row = one_row(expected_wait, 8, "AM Peak")

        assert row["n_headways"] == 3
        assert row["max_rt_headway_seconds"] == pytest.approx(1751.0)
        assert row["rt_expected_wait_seconds"] == pytest.approx(4997298 / 7432)
        assert row["excess_wait_seconds"] == pytest.approx(4997298 / 7432 - 450)
        assert row["percent_time_excess_wait"] == pytest.approx(1016 / 3716)

    def test_a_skip_is_still_not_bridged(self):
        """The same visits with 4007021 ``Skipped`` (it ran, without stopping)
        leave both gaps around it unmeasured, as before."""
        tables = load("canceled_trip")
        visits = tables.stop_visits
        skipped = visits["schedule_relationship"] == "Missing"
        tables = tables._replace(
            stop_visits=visits.assign(
                schedule_relationship=visits["schedule_relationship"].mask(skipped, "Skipped")
            )
        )
        row = one_row(run(tables), 8, "AM Peak")

        assert row["n_headways"] == 2
        assert row["max_rt_headway_seconds"] == pytest.approx(1001.0)
