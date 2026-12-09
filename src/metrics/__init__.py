"""TSP metrics computed from TIDES stop visits.

Each metric takes the ``TidesTables`` pair a converter produces and returns
its table(s), by stop on a pattern and day part:

- ``calculate_travel_time_variability``: the p80/p20 ratio of segment travel
  times between timepoints, with p50 travel time and p50/p20 speed
- ``calculate_corridor_speed``: the same, end to end over each pattern, by
  day part or hour
- ``count_speed_errors``: per trip, how many segment speeds were too fast to
  be real
- ``calculate_expected_wait``: expected and excess wait from headways at
  every stop
- ``calculate_on_time_performance``: deviation from the scheduled arrival at
  timepoints, per stop and pooled

Only ``In service`` trips count, service dates are pooled, and no metric
reports at a pattern's first stop. The rules each metric follows, and the
real-data fixtures that pin them, are in ``tests/metrics/README.md``.
"""

from metrics.day_parts import TIME_PERIOD_ORDER, TIME_PERIODS
from metrics.expected_wait import calculate_expected_wait
from metrics.on_time_performance import (
    EARLY_SECONDS,
    LATE_SECONDS,
    OnTimePerformance,
    calculate_on_time_performance,
)
from metrics.travel_time import (
    MAX_SPEED_MPH,
    calculate_corridor_speed,
    calculate_travel_time_variability,
    count_speed_errors,
)

__all__ = [
    "EARLY_SECONDS",
    "LATE_SECONDS",
    "MAX_SPEED_MPH",
    "OnTimePerformance",
    "TIME_PERIODS",
    "TIME_PERIOD_ORDER",
    "calculate_corridor_speed",
    "calculate_expected_wait",
    "calculate_on_time_performance",
    "calculate_travel_time_variability",
    "count_speed_errors",
]
