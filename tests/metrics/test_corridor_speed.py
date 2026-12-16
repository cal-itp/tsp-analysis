"""Corridor speed (first to last timepoint), on the sample's TIDES tables."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from metrics import calculate_corridor_speed
from tests.metrics.conftest import METRES_PER_MILE

ECR1188 = "SamTrans232:ECR1188"


@pytest.fixture(scope="module")
def corridor_speed_values(tables) -> pd.DataFrame:
    return calculate_corridor_speed(tables)


def linear_quantile(values: list[float], q: float) -> float:
    """pandas' default quantile, by hand: position q * (n - 1) in sorted values."""
    values = sorted(values)
    position = q * (len(values) - 1)
    low = int(np.floor(position))
    high = min(low + 1, len(values) - 1)
    return values[low] + (position - low) * (values[high] - values[low])


class TestCorridorSpeed:
    def test_one_run_per_scheduled_trip(
        self, corridor_speed_values, tables, pattern_stops
    ):
        """
        Check there is one entry in n_travel_times per trip with trips_performed = "scheduled"
        or trips_performed = "added" that has a record for the first and last trip. # TODO: changed this - implement, confirm it is tested
        """

        # get the first and last timepoints
        timepoints = pattern_stops.loc[pattern_stops["timepoint"].eq(True)]
        ends = timepoints.groupby("pattern_id")["scheduled_stop_sequence"].agg(
            ["min", "max"]
        )

        # get scheduled trips
        trips = tables.trips_performed
        scheduled = trips.loc[
            trips["schedule_relationship"] == "Scheduled", "trip_id_performed"
        ]
        visits = tables.stop_visits.loc[
            tables.stop_visits["trip_id_performed"].isin(scheduled)
            & (tables.stop_visits["schedule_relationship"] == "Scheduled")
        ].merge(ends, left_on="pattern_id", right_index=True)

        # get stop visit records at the first timepoint
        at_start = set(
            visits.loc[
                visits["scheduled_stop_sequence"] == visits["min"], "trip_id_performed"
            ]
        )
        # get stop visit records at the last timepoint
        at_end = set(
            visits.loc[
                visits["scheduled_stop_sequence"] == visits["max"], "trip_id_performed"
            ]
        )

        # assert one entry per trip that served the first and last timepoint
        assert corridor_speed_values["n_travel_times"].sum() == len(at_start & at_end)

        # the canceled and added trips run no corridor
        assert not corridor_speed_values["pattern_id"].isna().any()

    def test_representative_case(self, corridor_speed_values):
        """
        Check that p50speed, p20speed, variation, travel time matches for a representative case.

        Logic:
        ECR1188, Early AM: the runs that both departed the first timepoint (stop
        332014, seq 1) before 07:00 and reached the last timepoint (347082, seq 80).
        Departure from seq 1 to arrival at seq 80:
          4001001  04:39:31 -> 06:12:49  5598 s
          4001007  05:09:51 -> 06:47:10  5839 s
          4001009  05:25:30 -> 07:02:29  5819 s
          4001013  05:39:52 -> 07:27:04  6432 s
          4001015  05:55:27 -> 07:42:17  6410 s
          4001017  06:11:50 -> 08:05:25  6815 s
          4001019  06:25:07 -> 08:40:57  8150 s
          4001021  06:39:55 -> 09:01:49  8514 s
          4001023  06:52:12 -> 08:59:09  7617 s
        Sorted corridor travel times (seconds) 5598, 5819, 5839, 6410, 6432, 6815, 7617, 8150, 8514:
          p50 = position 4: 6432
          p80 = position 6.4: 7617 + 0.4 * 533 = 7830.2
          p20 = position 1.6: 5819 + 0.6 * 20 = 5831
          variability = 7830.2 / 5831
        Each trip's distance is 44257 m (27.50 mi): speed = miles / hours
        """

        row = corridor_speed_values.loc[
            (corridor_speed_values["pattern_id"] == ECR1188)
            & (corridor_speed_values["time_period"] == "Early AM")
        ]
        assert len(row) == 1
        row = row.iloc[0]
        times = [5598, 5839, 5819, 6432, 6410, 6815, 8150, 8514, 7617]
        miles = 44257 / METRES_PER_MILE
        speeds = [miles / (t / 3600) for t in times]
        assert row["n_travel_times"] == 9
        assert row["p50_travel_time_seconds"] == pytest.approx(6432)
        assert row["p80_travel_time_seconds"] == pytest.approx(7830.2)
        assert row["p20_travel_time_seconds"] == pytest.approx(5831)
        assert row["travel_time_variability"] == pytest.approx(7830.2 / 5831)
        assert row["p50_speed_mph"] == pytest.approx(linear_quantile(speeds, 0.5))
        assert row["p20_speed_mph"] == pytest.approx(linear_quantile(speeds, 0.2))
        assert row["distance_miles"] == pytest.approx(miles)

    def test_distance_is_shape_distance(self, corridor_speed_values, shape_metres):
        """distance = shape distance"""
        for row in corridor_speed_values.itertuples():
            metres = shape_metres(row.pattern_id, row.start_stop_id, row.end_stop_id)
            # stop_visits.distance is whole metres, one rounding per stop
            assert row.distance_miles * METRES_PER_MILE == pytest.approx(metres, abs=50)
