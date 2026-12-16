"""Segment travel times and speeds (``calculate_speed_metrics``), on the sample.

Two rows of the test sheet: segments between timepoints, and between every
pair of consecutive stops (``between="stops"``). A segment gets a row per day
part in which some bus departed its first stop; a segment no bus departed
(on the sample's single-trip patterns, say, where that bus skipped the stop)
has no row.
"""

from __future__ import annotations

import pandas as pd
import pytest

from metrics import calculate_speed_metrics
from tests.metrics.conftest import METRES_PER_MILE
from tests.metrics.test_corridor_speed import linear_quantile

ECR1188 = "SamTrans232:ECR1188"
SEGMENT = ["pattern_id", "scheduled_stop_sequence"]


def consecutive_pairs(stops: pd.DataFrame) -> pd.DataFrame:
    """Each stop in ``stops`` with the one before it on its pattern."""
    stops = stops.sort_values(SEGMENT)
    return stops.assign(
        start_sequence=stops.groupby("pattern_id")["scheduled_stop_sequence"].shift(),
        start_stop_id=stops.groupby("pattern_id")["stop_id"].shift(),
    ).dropna(subset=["start_sequence"])


def departed_pairs(pairs: pd.DataFrame, tables) -> set[tuple]:
    """The pairs whose first stop some running bus departed."""
    visits = tables.stop_visits
    departed = visits.loc[
        (visits["schedule_relationship"] == "Scheduled")
        & visits["actual_departure_time"].notna(),
        ["pattern_id", "scheduled_stop_sequence"],
    ].drop_duplicates()
    started = pairs.merge(
        departed.rename(columns={"scheduled_stop_sequence": "start_sequence"}).astype(
            {"start_sequence": "float64"}
        ),
        on=["pattern_id", "start_sequence"],
    )
    return set(zip(started["pattern_id"], started["scheduled_stop_sequence"]))


def check_one_row_per_pair(speeds, pairs, tables) -> None:
    assert not speeds.duplicated([*SEGMENT, "time_period"]).any()
    assert set(
        zip(speeds["pattern_id"], speeds["scheduled_stop_sequence"])
    ) == departed_pairs(pairs, tables)


def check_distance_is_shape_distance(speeds, pairs, shape_metres) -> None:
    measured = speeds.dropna(subset=["distance_miles"]).merge(
        pairs[[*SEGMENT, "start_stop_id"]], on=SEGMENT
    )
    assert len(measured) > 0
    for row in measured.itertuples():
        metres = shape_metres(row.pattern_id, row.start_stop_id, row.stop_id)
        # stop_visits.distance is whole metres, one rounding per stop
        assert row.distance_miles * METRES_PER_MILE == pytest.approx(metres, abs=25)


def row_at(speeds, sequence: int, time_period: str = "Early AM") -> pd.Series:
    row = speeds.loc[
        (speeds["pattern_id"] == ECR1188)
        & (speeds["scheduled_stop_sequence"] == sequence)
        & (speeds["time_period"] == time_period)
    ]
    assert len(row) == 1
    return row.iloc[0]


class TestTimepointSpeedsInTimepointMode:
    @pytest.fixture(scope="class")
    @classmethod
    def speeds(cls, tables) -> pd.DataFrame:
        return calculate_speed_metrics(tables, between="timepoints")

    @pytest.fixture(scope="class")
    @classmethod
    def pairs(cls, pattern_stops) -> pd.DataFrame:
        return consecutive_pairs(pattern_stops.loc[pattern_stops["timepoint"].eq(True)])

    def test_one_row_per_timepoint_pair(self, speeds, pairs, tables):
        """Test that there is one entry per sequential pair of timepoints"""
        check_one_row_per_pair(speeds, pairs, tables)
        # ECR1188 and ECR1189, run by several buses, have every pair
        for pattern in [ECR1188, "SamTrans232:ECR1189"]:
            on_pattern = pairs.loc[
                pairs["pattern_id"] == pattern, "scheduled_stop_sequence"
            ]
            reported = speeds.loc[
                speeds["pattern_id"] == pattern, "scheduled_stop_sequence"
            ]
            assert set(reported) == set(on_pattern)

    def test_representative_case(self, speeds):
        """
        Check that p50speed, p20speed, variation, travel time matches for a representative pair of timepoints + period

        ECR1188, timepoint 333505 (seq 8) to 335631 (seq 21), Early AM:
        Departure from seq 8 to arrival at seq 21:
          4001001  04:51:32 -> 05:05:26   834 s
          4001003  05:07:28 -> 05:20:21   773 s
          4001007  05:19:42 -> 05:33:34   832 s
          4001009  05:34:45 -> 05:48:54   849 s
          4001013  05:50:27 -> 06:05:52   925 s
          4001015  06:07:55 -> 06:21:37   822 s
          4001017  06:22:14 -> 06:38:01   947 s
          4001019  06:37:58 -> 06:52:24   866 s
          4001021  06:50:10 -> 07:07:21  1031 s
        Sorted travel times between stops (sec) 773, 822, 832, 834, 849, 866, 925, 947, 1031:
          p50 = position 4: 849
          p80 = position 6.4: 925 + 0.4 * 22 = 933.8
          p20 = position 1.6: 822 + 0.6 * 10 = 828
        Each trip's distance is 7465 m: the sum of stop_visits.distance over
        its served visits after seq 8, up to and including seq 21
        """
        row = row_at(speeds, 21)
        times = [834, 773, 832, 849, 925, 822, 947, 866, 1031]
        miles = 7465 / METRES_PER_MILE
        speeds_mph = [miles / (t / 3600) for t in times]
        assert row["n_travel_times"] == 9
        assert row["p50_travel_time_seconds"] == pytest.approx(849)
        assert row["p80_travel_time_seconds"] == pytest.approx(933.8)
        assert row["p20_travel_time_seconds"] == pytest.approx(828)
        assert row["travel_time_variability"] == pytest.approx(933.8 / 828)
        assert row["p50_speed_mph"] == pytest.approx(linear_quantile(speeds_mph, 0.5))
        assert row["p20_speed_mph"] == pytest.approx(linear_quantile(speeds_mph, 0.2))
        assert row["distance_miles"] == pytest.approx(miles)

    def test_distance_is_shape_distance(self, speeds, pairs, shape_metres):
        """Check that distance = shape distance"""
        check_distance_is_shape_distance(speeds, pairs, shape_metres)


class TestTimepointSpeedsInStopsMode:
    @pytest.fixture(scope="class")
    @classmethod
    def speeds(cls, tables) -> pd.DataFrame:
        return calculate_speed_metrics(tables, between="stops")

    @pytest.fixture(scope="class")
    @classmethod
    def pairs(cls, pattern_stops) -> pd.DataFrame:
        return consecutive_pairs(pattern_stops)

    def test_one_row_per_stop_pair(self, speeds, pairs, tables):
        """One entry per timepoint pair"""
        check_one_row_per_pair(speeds, pairs, tables)

    def test_representative_case(self, speeds):
        """
        Check that p50speed, p20speed, variation, travel time matches for a representative pair of stops and time period

        ECR1188, stop 332215 (seq 5) to 332235 (seq 6), Early AM: the trips
        that departed seq 5 before 07:00 and served seq 6:
          4001001  04:46:33 -> 04:47:11  38 s
          4001007  05:13:45 -> 05:14:26  41 s
          4001009  05:30:06 -> 05:30:46  40 s
          4001019  06:31:05 -> 06:32:11  66 s
          4001021  06:45:03 -> 06:45:38  35 s
        Sorted stop-to-stop times (sec) 35, 38, 40, 41, 66:
          p50 = position 2: 40
          p80 = position 3.2: 41 + 0.2 * 25 = 46
          p20 = position 0.8: 35 + 0.8 * 3 = 37.4
        Each trip's distance is seq 6's stop_visits.distance, 272 m
        """
        row = row_at(speeds, 6)
        times = [38, 41, 40, 66, 35]
        miles = 272 / METRES_PER_MILE
        speeds_mph = [miles / (t / 3600) for t in times]
        assert row["n_travel_times"] == 5
        assert row["p50_travel_time_seconds"] == pytest.approx(40)
        assert row["p80_travel_time_seconds"] == pytest.approx(46)
        assert row["p20_travel_time_seconds"] == pytest.approx(37.4)
        assert row["travel_time_variability"] == pytest.approx(46 / 37.4)
        assert row["p50_speed_mph"] == pytest.approx(linear_quantile(speeds_mph, 0.5))
        assert row["p20_speed_mph"] == pytest.approx(linear_quantile(speeds_mph, 0.2))
        assert row["distance_miles"] == pytest.approx(miles)

    def test_distance_is_shape_distance(self, speeds, pairs, shape_metres):
        """distance = shape distance"""
        check_distance_is_shape_distance(speeds, pairs, shape_metres)
