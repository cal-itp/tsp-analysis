"""Expected and excess wait, on the sample's TIDES tables."""

from __future__ import annotations

import pandas as pd
import pytest

from metrics import calculate_expected_wait

ECR1188 = "SamTrans232:ECR1188"


@pytest.fixture(scope="module")
def expected_wait(tables) -> pd.DataFrame:
    return calculate_expected_wait(tables)


class TestExpectedWait:
    def test_one_row_per_stop_but_the_first(self, expected_wait, pattern_stops, tables):
        """
        Check there is one entry per stop (pattern_id + scheduled_stop_sequence + time_period) that has multiple actual time records,
        excluding the first stop.
        """
        # Get trips that ran
        trips = tables.trips_performed
        ran = trips.loc[trips["schedule_relationship"].isin(["Scheduled", "Canceled"])]
        # Get # trips that ran per pattern_id,
        # filtered for patterns that run more than once on the test dataset
        repeated = ran["pattern_id"].value_counts()
        repeated = set(repeated.index[repeated > 1])
        # assert that there are >0 successful runs on the test dataset,
        # and that they are keyed by pattern_id + scheduled_stop_sequence + time_period
        assert repeated
        assert not expected_wait.duplicated(
            ["pattern_id", "scheduled_stop_sequence", "time_period"]
        ).any()
        for pattern in repeated:
            # stops on pattern
            stops = pattern_stops.loc[pattern_stops["pattern_id"] == pattern]
            # stop sequences on pattern except the first one
            but_first = set(stops["scheduled_stop_sequence"]) - {
                stops["scheduled_stop_sequence"].min()
            }
            # stop seqence expected wait results on pattern
            reported = expected_wait.loc[
                expected_wait["pattern_id"] == pattern, "scheduled_stop_sequence"
            ]
            # confirm that all stop sequence values are present
            assert set(reported) == but_first

    def test_representative_case(self, expected_wait):
        """
        Check that expected wait, schedule expectation, actual expectation, percent over all match for a representative stop / time period
        ECR1188, stop 332238 (seq 4), Early AM (04:00 to 07:00). Some buses
        passed it with no APC record (Skipped):
          trip      scheduled  actual
          4001001   04:44:07   (skipped)
          4001003   04:59:07   05:02:24
          4001007   05:14:07   (skipped)
          4001009   05:29:07   05:28:55
          4001013   05:44:07   05:43:36
          4001015   05:59:07   05:58:34
          4001017   06:14:07   06:16:23
          4001019   06:29:07   06:29:52
          4001021   06:44:07   06:43:35
          4001023   06:56:07   (skipped)
          4001025   07:06:07   (skipped, AM Peak: ends the scheduled gap across 07:00)
        We remove headways that cross a skipped stop arrival, leaving the five from 4001009 to 4001021,
        with lengths of 881s, 898, 1069, 809, 823 (sum 4480, sum H^2 4057136), in order. Therefore
        Actual expected wait = sum(headways)^2 / (2*sum(headways)) = 4057136 / (2 * 4480)
        Scheduled: no skips
          scheduled = (8 * 900^2 / 2 + 720^2 / 2 + (600^2 - 367^2) / 2)
                      / (7200 + 720 + 233) = 3611855.5 / 8153
          excess = actual - scheduled
        Percent over: only 1069s is over, by 169 seconds, over the 4480 s measured
        """
        row = expected_wait.loc[
            (expected_wait["pattern_id"] == ECR1188)
            & (expected_wait["scheduled_stop_sequence"] == 4)
            & (expected_wait["time_period"] == "Early AM")
        ]
        assert len(row) == 1
        row = row.iloc[0]
        actual = 4057136 / (2 * 4480)
        scheduled = 3611855.5 / 8153
        assert row["n_headways"] == 5
        assert row["n_scheduled_headways"] == 10
        assert row["mean_rt_headway_seconds"] == pytest.approx(4480 / 5)
        assert row["median_rt_headway_seconds"] == pytest.approx(881)
        assert row["max_rt_headway_seconds"] == pytest.approx(1069)
        assert row["scheduled_expected_wait_seconds"] == pytest.approx(scheduled)
        assert row["rt_expected_wait_seconds"] == pytest.approx(actual)
        assert row["excess_wait_seconds"] == pytest.approx(actual - scheduled)
        assert row["percent_time_excess_wait"] == pytest.approx(169 / 4480)
