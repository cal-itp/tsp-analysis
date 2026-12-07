"""Trip duration variability: how much segment travel times spread, by day part.

The rules, and the fixtures that pin them, are in ``tests/metrics/README.md``
and ``tests/metrics/test_travel_time_variability.py``. In short:

- a segment runs from one timepoint on a pattern to the next, and is reported
  at the timepoint it ends at. A trip's travel time on it is its actual
  arrival there less its actual departure from the timepoint before
- the travel time is measured only if the trip served both ends; it is never
  bridged back to an earlier timepoint, and a negative one is dropped
- its day part is the clock hour of the bus's actual departure from the
  segment's first timepoint, and the whole travel time goes there. A trip that
  skipped that timepoint has no departure, so it is not on the segment
- with ``between="stops"``, every pattern stop counts as a timepoint, so a
  segment runs from one stop to the next. The rules above are otherwise the
  same; a skip at either end leaves the trip's travel time unmeasured
"""

from __future__ import annotations

from typing import Literal

import pandas as pd

from converters.schema import TRIP_KEY, TidesTables
from metrics._common import STOP, percentile_column, stop_visits
from metrics.day_parts import day_part

COLUMNS_AFTER_PERCENTILES = ["n_travel_times", "n_service_dates"]


def calculate_travel_time_variability(
    tables: TidesTables,
    *,
    upper_percentile: float = 0.8,
    lower_percentile: float = 0.2,
    between: Literal["timepoints", "stops"] = "timepoints",
) -> pd.DataFrame:
    """The p80/p20 ratio of segment travel times, per segment and day part.

    Trips from every service date in ``tables`` are pooled. Segments run
    between consecutive timepoints, or with ``between="stops"`` between
    consecutive pattern stops (every stop treated as a timepoint).

    Returns:
        One row per segment and day part some trip departed it in:
        ``pattern_id``, ``scheduled_stop_sequence`` and ``stop_id`` (the
        timepoint the segment ends at), ``time_period`` (an ordered
        categorical), ``travel_time_variability`` (upper over lower
        percentile), the two percentiles in seconds (named after the
        percentiles, e.g. ``p80_travel_time_seconds``), ``n_travel_times`` and
        ``n_service_dates``. A row whose trips yielded no travel time has
        ``n_travel_times`` 0 and NaN percentiles. The pattern's first timepoint
        ends no segment and has no row.
    """
    trip = list(TRIP_KEY)
    if between not in ("timepoints", "stops"):
        raise ValueError(f'between must be "timepoints" or "stops", not {between!r}')
    visits = stop_visits(tables)
    # a trip that did not run has no travel time, nor any segment to keep
    visits = visits.loc[~visits["missing"]]
    timepoints = visits if between == "stops" else visits.loc[visits["timepoint"]]

    # each timepoint's predecessor on its pattern
    order = (
        timepoints[["pattern_id", "scheduled_stop_sequence"]]
        .drop_duplicates()
        .sort_values(["pattern_id", "scheduled_stop_sequence"])
    )
    order["start_sequence"] = order.groupby("pattern_id")[
        "scheduled_stop_sequence"
    ].shift()
    ends = timepoints.merge(
        order.dropna(subset=["start_sequence"]),
        on=["pattern_id", "scheduled_stop_sequence"],
    )

    # the trip's visit at the segment's first timepoint. Only a served one has
    # a departure to place the segment by
    starts = timepoints.loc[
        timepoints["served"] & timepoints["actual_departure_time"].notna(),
        trip + ["pattern_id", "scheduled_stop_sequence", "actual_departure_time"],
    ].rename(
        columns={
            "scheduled_stop_sequence": "start_sequence",
            "actual_departure_time": "start_departure",
        }
    )
    segments = ends.merge(starts, on=trip + ["pattern_id", "start_sequence"])

    travel = (segments["actual_arrival_time"] - segments["start_departure"]).dt.total_seconds()
    # a negative travel time means the source disagreed with itself about the
    # order of two stops: drop it rather than let it into the percentiles
    segments["travel_time_seconds"] = travel.where(segments["served"] & (travel >= 0))
    segments["time_period"] = day_part(segments["start_departure"])

    by_segment = segments.groupby(STOP + ["time_period"], observed=True)
    travel_time = by_segment["travel_time_seconds"]
    upper = travel_time.quantile(upper_percentile).rename(
        percentile_column(upper_percentile, "travel_time_seconds")
    )
    lower = travel_time.quantile(lower_percentile).rename(
        percentile_column(lower_percentile, "travel_time_seconds")
    )
    result = pd.concat(
        [
            (upper / lower).rename("travel_time_variability"),
            upper,
            lower,
            travel_time.count().rename("n_travel_times"),
            by_segment["service_date"].nunique().rename("n_service_dates"),
        ],
        axis=1,
    ).reset_index()
    for column in COLUMNS_AFTER_PERCENTILES:
        result[column] = result[column].astype("int64")
    return result.sort_values(
        ["pattern_id", "scheduled_stop_sequence", "time_period"], ignore_index=True
    )
