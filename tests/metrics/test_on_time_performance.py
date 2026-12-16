"""On-time performance, on the sample's TIDES tables."""

from __future__ import annotations

import pytest

from metrics import calculate_on_time_performance
from metrics.on_time_performance import OnTimePerformance

ECR1189 = "SamTrans232:ECR1189"


@pytest.fixture(scope="module")
def on_time_performance(tables) -> OnTimePerformance:
    return calculate_on_time_performance(tables)


class TestOnTimePerformance:
    def test_one_row_per_timepoint_but_the_first(
        self, on_time_performance, pattern_stops, tables
    ):
        """Check there is one entry per timepoint, except the first"""
        by_stop = on_time_performance.by_stop
        assert not by_stop.duplicated(
            ["pattern_id", "scheduled_stop_sequence", "time_period"]
        ).any()
        trips = tables.trips_performed
        ran = set(
            trips.loc[
                trips["schedule_relationship"] == "Scheduled", "pattern_id"
            ].dropna()
        )
        timepoints = pattern_stops.loc[
            pattern_stops["timepoint"].eq(True) & pattern_stops["pattern_id"].isin(ran)
        ]
        first = timepoints.groupby("pattern_id")["scheduled_stop_sequence"].transform(
            "min"
        )
        expected = timepoints.loc[timepoints["scheduled_stop_sequence"] != first]
        assert set(
            zip(by_stop["pattern_id"], by_stop["scheduled_stop_sequence"])
        ) == set(zip(expected["pattern_id"], expected["scheduled_stop_sequence"]))

    def test_representative_case(self, on_time_performance):
        """
        Check that average deviation, average earliness all match for a representative stop + time period
        ECR1189, timepoint 341152 (seq 29), Early AM: the trips scheduled to
        arrive before 07:00:
          trip         scheduled  actual    deviation
          4001002      04:35:00   04:33:58    -62 s  early (-60 or less)
          4001004      05:05:00   05:06:18    +78 s
          4001006      05:35:00   05:39:03   +243 s
          4001008      05:50:00   05:59:39   +579 s  late (+300 or more)
          4001012      06:06:00   06:01:43   -257 s  early
          4001014-814  06:21:00   06:50:31  +1771 s  late
          4001016      06:38:00   06:48:09   +609 s  late
          4001018      06:54:00   06:57:15   +195 s
        Absolute deviations sorted (seconds): 62, 78, 195, 243, 257, 579, 609, 1771
          p50 = position 3.5: (243 + 257) / 2 = 250
          p80 = position 5.6: 579 + 0.6 * 30 = 597
        Early 2 of 8, late 3 of 8, on time 3 of 8
        """
        by_stop = on_time_performance.by_stop
        row = by_stop.loc[
            (by_stop["pattern_id"] == ECR1189)
            & (by_stop["scheduled_stop_sequence"] == 29)
            & (by_stop["time_period"] == "Early AM")
        ]
        assert len(row) == 1
        row = row.iloc[0]
        assert row["n_timepoint_arrivals"] == 8
        assert row["p50_absolute_deviation_seconds"] == pytest.approx(250)
        assert row["p80_absolute_deviation_seconds"] == pytest.approx(597)
        assert row["proportion_early"] == pytest.approx(2 / 8)
        assert row["proportion_late"] == pytest.approx(3 / 8)
        assert row["schedule_adherence"] == pytest.approx(3 / 8)
