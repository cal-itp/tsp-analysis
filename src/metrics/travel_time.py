"""Travel time and speed: per segment by day part, and corridor-wide.

The rules, and the evidence for them, are in ``docs/metric_rules.md``; the
tests are in ``tests/metrics/test_corridor_speed.py`` and
``tests/metrics/test_timepoint_speeds.py``. In short:

- a segment runs from one timepoint on a pattern to the next, and is
  reported at the timepoint it ends at. A trip's travel time on it is its actual
  arrival there less its actual departure from the timepoint before
- the travel time is measured only if the trip served both ends; it is never
  bridged back to an earlier timepoint, and a negative one is dropped. A trip
  that served a stop off its pattern between the two ran a detour, not the
  segment: its travel time there is dropped
- its day part is the clock hour of the bus's actual departure from the
  segment's first timepoint, and the whole travel time goes there. A trip that
  skipped that timepoint has no departure, so it is not on the segment
- with ``between="stops"``, every pattern stop counts as a timepoint, so a
  segment runs from one stop to the next. The rules above are otherwise the
  same; a skip at either end leaves the trip's travel time unmeasured
- a trip's distance over a segment is the sum of ``stop_visits.distance`` over
  its served visits after the first, up to and including the last (null if
  any is), and its speed is that over its travel time. A speed over
  ``max_speed_mph`` is an error: the speed and the travel time are dropped. A
  zero travel time is an infinite speed. With no distance, nothing is checked
- the corridor is a pattern's first timepoint to its last, one run per trip
  that served both, grouped by day part or clock hour of its departure
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd

from converters.validation import IN_SERVICE, TRIP_KEY, TidesTables
from metrics._common import SERVED, STOP, percentile_column, stop_visits
from metrics.day_parts import day_part

COLUMNS_AFTER_PERCENTILES = ["n_travel_times", "n_service_dates"]

METRES_PER_MILE = 1609.344
# a speed above this is not a bus on El Camino: the times or the distance are
# wrong
MAX_SPEED_MPH = 60.0
MEDIAN = 0.5

CANCELED = "Canceled"


def _check_between(between: str) -> None:
    if between not in ("timepoints", "stops"):
        raise ValueError(f'between must be "timepoints" or "stops", not {between!r}')


def _ends(tables: TidesTables, between: str) -> pd.DataFrame:
    """The visits that can start or end a segment: timepoints (or every
    pattern stop), of trips that ran."""
    visits = stop_visits(tables)
    # a trip that did not run has no travel time, nor any segment to keep
    visits = visits.loc[~visits["missing"]]
    return visits if between == "stops" else visits.loc[visits["timepoint"]]


def _running_totals(tables: TidesTables) -> pd.DataFrame:
    """Per served visit of an in-service trip, running totals along the trip.

    ``distance_so_far`` and ``unknown_so_far`` (distances summed, and nulls
    counted, over the trip's served visits up to and including this one),
    and ``detours_so_far`` (served stops off the pattern up to this one). The
    difference between two visits' totals covers the visits after the first,
    up to and including the second. Off-pattern visits count here even though
    no metric reports at them.
    """
    key = list(TRIP_KEY)
    trips = tables.trips_performed
    in_service = trips.loc[trips["trip_type"] == IN_SERVICE, key].drop_duplicates()
    visits = tables.stop_visits.merge(in_service, on=key)
    served = visits.loc[visits["schedule_relationship"] == SERVED].sort_values(
        key + ["trip_stop_sequence"]
    )
    if "distance" in served.columns:
        distance = served["distance"].astype("Float64")
    else:
        distance = pd.Series(pd.NA, index=served.index, dtype="Float64")
    totals = served[key + ["trip_stop_sequence"]].copy()
    by_trip = [served[k] for k in key]
    totals["distance_so_far"] = (
        distance.fillna(0).groupby(by_trip).cumsum().astype(float)
    )
    totals["unknown_so_far"] = distance.isna().astype(int).groupby(by_trip).cumsum()
    totals["detours_so_far"] = (
        served["scheduled_stop_sequence"].isna().astype(int).groupby(by_trip).cumsum()
    )
    return totals


def _runs(
    tables: TidesTables,
    ends: pd.DataFrame,
    pairs: pd.DataFrame,
    *,
    max_speed_mph: float,
    keep_unfinished: bool = False,
) -> pd.DataFrame:
    """One row per trip on each (start, end) pair of pattern stops it departed.

    ``pairs`` has ``pattern_id``, ``start_sequence`` and
    ``scheduled_stop_sequence`` (the end). A trip is on a pair if it served the
    start with a departure; with ``keep_unfinished``, even if it has no visit
    at the end. Adds ``travel_time_seconds`` (null if unmeasured, negative,
    detoured or an error), ``distance_metres``, ``speed_mph`` (null if
    unchecked or an error), ``checked`` and ``error``.
    """
    trip = list(TRIP_KEY)
    starts = ends.loc[
        ends["served"] & ends["actual_departure_time"].notna(),
        trip
        + [
            "pattern_id",
            "scheduled_stop_sequence",
            "trip_stop_sequence",
            "actual_departure_time",
        ],
    ].rename(
        columns={
            "scheduled_stop_sequence": "start_sequence",
            "trip_stop_sequence": "start_trip_stop_sequence",
            "actual_departure_time": "start_departure",
        }
    )
    on_pairs = starts.merge(pairs, on=["pattern_id", "start_sequence"])
    end_visits = ends[
        trip
        + [
            "pattern_id",
            "scheduled_stop_sequence",
            "stop_id",
            "trip_stop_sequence",
            "served",
            "actual_arrival_time",
        ]
    ]
    runs = on_pairs.merge(
        end_visits,
        on=trip + ["pattern_id", "scheduled_stop_sequence"],
        how="left" if keep_unfinished else "inner",
    )
    runs["served"] = runs["served"].astype("boolean").fillna(False).astype(bool)

    totals = _running_totals(tables)
    totals_columns = ["distance_so_far", "unknown_so_far", "detours_so_far"]
    at_start = totals.rename(
        columns={"trip_stop_sequence": "start_trip_stop_sequence"}
        | {c: f"start_{c}" for c in totals_columns}
    )
    runs = runs.merge(at_start, on=trip + ["start_trip_stop_sequence"], how="left")
    runs = runs.merge(totals, on=trip + ["trip_stop_sequence"], how="left")

    travel = (runs["actual_arrival_time"] - runs["start_departure"]).dt.total_seconds()
    detoured = (runs["detours_so_far"] - runs["start_detours_so_far"]) > 0
    # a negative travel time means the source disagreed with itself about the
    # order of two stops: drop it rather than let it into the percentiles
    measured = runs["served"] & (travel >= 0) & ~detoured
    known = (runs["unknown_so_far"] - runs["start_unknown_so_far"]) == 0
    distance = (runs["distance_so_far"] - runs["start_distance_so_far"]).where(
        measured & known
    )
    seconds = travel.where(measured)
    speed = distance / seconds * 3600 / METRES_PER_MILE
    # no bus covers ground in no time: a zero travel time is an error
    speed = speed.mask(distance.notna() & (seconds == 0), np.inf)

    runs["checked"] = distance.notna()
    runs["error"] = runs["checked"] & (speed > max_speed_mph)
    runs["travel_time_seconds"] = seconds.mask(runs["error"])
    runs["speed_mph"] = speed.mask(runs["error"])
    runs["distance_metres"] = distance.mask(runs["error"])
    return runs


def _summarise(
    runs: pd.DataFrame,
    group: list[str],
    *,
    upper_percentile: float,
    lower_percentile: float,
) -> pd.DataFrame:
    by_group = runs.groupby(group, observed=True)
    travel_time = by_group["travel_time_seconds"]
    speed = by_group["speed_mph"]
    upper = travel_time.quantile(upper_percentile).rename(
        percentile_column(upper_percentile, "travel_time_seconds")
    )
    lower = travel_time.quantile(lower_percentile).rename(
        percentile_column(lower_percentile, "travel_time_seconds")
    )
    slow = 1 - upper_percentile
    result = pd.concat(
        [
            (upper / lower).rename("travel_time_variability"),
            upper,
            travel_time.quantile(MEDIAN).rename(
                percentile_column(MEDIAN, "travel_time_seconds")
            ),
            lower,
            speed.quantile(MEDIAN).rename(percentile_column(MEDIAN, "speed_mph")),
            speed.quantile(slow).rename(percentile_column(slow, "speed_mph")),
            (by_group["distance_metres"].median() / METRES_PER_MILE).rename(
                "distance_miles"
            ),
            travel_time.count().rename("n_travel_times"),
            by_group["service_date"].nunique().rename("n_service_dates"),
        ],
        axis=1,
    ).reset_index()
    for column in result.columns[len(group) :]:
        if column in COLUMNS_AFTER_PERCENTILES:
            result[column] = result[column].astype("int64")
        else:
            result[column] = result[column].astype(float)
    return result


def _segment_pairs(ends: pd.DataFrame) -> pd.DataFrame:
    """Each pattern stop in ``ends`` and the one before it on its pattern."""
    order = (
        ends[["pattern_id", "scheduled_stop_sequence"]]
        .drop_duplicates()
        .sort_values(["pattern_id", "scheduled_stop_sequence"])
    )
    order["start_sequence"] = order.groupby("pattern_id")[
        "scheduled_stop_sequence"
    ].shift()
    return order.dropna(subset=["start_sequence"]).astype(
        {"start_sequence": order["scheduled_stop_sequence"].dtype}
    )


def _segment_runs(
    tables: TidesTables, between: str, max_speed_mph: float
) -> pd.DataFrame:
    ends = _ends(tables, between)
    return _runs(tables, ends, _segment_pairs(ends), max_speed_mph=max_speed_mph)


def calculate_speed_metrics(
    tables: TidesTables,
    *,
    upper_percentile: float = 0.8,
    lower_percentile: float = 0.2,
    between: Literal["timepoints", "stops"] = "timepoints",
    max_speed_mph: float = MAX_SPEED_MPH,
) -> pd.DataFrame:
    """Segment travel times and speeds, per segment and day part.

    Trips from every service date in ``tables`` are pooled. Segments run
    between consecutive timepoints, or with ``between="stops"`` between
    consecutive pattern stops (every stop treated as a timepoint). Speeds need
    ``stop_visits.distance``; without it they are NaN and nothing is checked.

    Returns:
        One row per segment and day part some trip departed it in:
        ``pattern_id``, ``scheduled_stop_sequence`` and ``stop_id`` (the
        timepoint the segment ends at), ``time_period`` (an ordered
        categorical), ``travel_time_variability`` (upper over lower
        percentile), the upper, median and lower travel times in seconds
        (named after the percentiles, e.g. ``p80_travel_time_seconds``), the
        median and slow speeds in mph (``p50_speed_mph``, and the percentile
        at one minus the upper, e.g. ``p20_speed_mph``), ``distance_miles``
        (the median trip's), ``n_travel_times`` and ``n_service_dates``. A
        row whose trips yielded no travel time has ``n_travel_times`` 0 and
        NaN for the rest. The pattern's first timepoint ends no segment and
        has no row.
    """
    _check_between(between)
    runs = _segment_runs(tables, between, max_speed_mph)
    runs["time_period"] = day_part(runs["start_departure"])
    result = _summarise(
        runs,
        STOP + ["time_period"],
        upper_percentile=upper_percentile,
        lower_percentile=lower_percentile,
    )
    return result.sort_values(
        ["pattern_id", "scheduled_stop_sequence", "time_period"], ignore_index=True
    )


def calculate_corridor_speed(
    tables: TidesTables,
    *,
    group_by: Literal["time_period", "hour"] = "time_period",
    upper_percentile: float = 0.8,
    lower_percentile: float = 0.2,
    max_speed_mph: float = MAX_SPEED_MPH,
) -> pd.DataFrame:
    """End-to-end travel times and speeds, per pattern and day part (or hour).

    The corridor is the pattern's first timepoint to its last. Each trip that
    served both gives one run, placed by the clock of its departure from the
    first: its day part, or with ``group_by="hour"`` its clock hour (0-23).
    Skips in between are ignored; a stop served off the pattern in between
    leaves the run out. Speeds, errors and percentiles are as in
    :func:`calculate_speed_metrics`.

    Returns:
        One row per pattern and group in which some trip left the first
        timepoint: ``pattern_id``, ``start_scheduled_stop_sequence``,
        ``start_stop_id``, ``end_scheduled_stop_sequence``, ``end_stop_id``,
        ``time_period`` (ordered categorical) or ``departure_hour`` (int),
        then the columns of :func:`calculate_speed_metrics` from
        ``travel_time_variability`` on.
    """
    if group_by not in ("time_period", "hour"):
        raise ValueError(f'group_by must be "time_period" or "hour", not {group_by!r}')
    ends = _ends(tables, "timepoints")
    stops = ends[["pattern_id", "scheduled_stop_sequence", "stop_id"]].drop_duplicates(
        ["pattern_id", "scheduled_stop_sequence"]
    )
    span = stops.groupby("pattern_id")["scheduled_stop_sequence"].agg(["min", "max"])
    pairs = pd.DataFrame(
        {
            "pattern_id": span.index,
            "start_sequence": span["min"].to_numpy(),
            "scheduled_stop_sequence": span["max"].to_numpy(),
        }
    )
    pairs = pairs.loc[pairs["start_sequence"] != pairs["scheduled_stop_sequence"]]
    runs = _runs(tables, ends, pairs, max_speed_mph=max_speed_mph, keep_unfinished=True)

    if group_by == "hour":
        group = "departure_hour"
        runs[group] = runs["start_departure"].dt.hour.astype("int64")
    else:
        group = "time_period"
        runs[group] = day_part(runs["start_departure"])
    result = _summarise(
        runs,
        ["pattern_id", "start_sequence", "scheduled_stop_sequence", group],
        upper_percentile=upper_percentile,
        lower_percentile=lower_percentile,
    )

    def stop_id_at(sequence: str) -> pd.Series:
        named = stops.rename(columns={"scheduled_stop_sequence": sequence})
        return result[["pattern_id", sequence]].merge(
            named, on=["pattern_id", sequence], how="left"
        )["stop_id"]

    result.insert(2, "start_stop_id", stop_id_at("start_sequence").to_numpy())
    result.insert(4, "end_stop_id", stop_id_at("scheduled_stop_sequence").to_numpy())
    result = result.rename(
        columns={
            "start_sequence": "start_scheduled_stop_sequence",
            "scheduled_stop_sequence": "end_scheduled_stop_sequence",
        }
    )
    for column in ["start_stop_id", "end_stop_id"]:
        result[column] = result[column].astype(stops["stop_id"].dtype)
    for column in ["start_scheduled_stop_sequence", "end_scheduled_stop_sequence"]:
        result[column] = result[column].astype("int64")
    return result.sort_values(["pattern_id", group], ignore_index=True)


def count_speed_errors(
    tables: TidesTables,
    *,
    between: Literal["timepoints", "stops"] = "timepoints",
    max_speed_mph: float = MAX_SPEED_MPH,
) -> pd.DataFrame:
    """How many of each trip's segment speeds were over ``max_speed_mph``.

    Segments are :func:`calculate_speed_metrics`'s, and a speed is
    checked where that function checks one.

    Returns:
        One row per in-service trip that ran: ``service_date``,
        ``trip_id_performed``, ``pattern_id``, ``n_speeds`` (segments with a
        speed checked), ``n_error_speeds`` (those over the limit) and
        ``proportion_error_speeds`` (NaN if none was checked).
    """
    _check_between(between)
    key = list(TRIP_KEY)
    runs = _segment_runs(tables, between, max_speed_mph)
    counts = runs.groupby(key).agg(
        n_speeds=("checked", "sum"), n_error_speeds=("error", "sum")
    )
    trips = tables.trips_performed
    ran = trips.loc[
        (trips["trip_type"] == IN_SERVICE)
        & (trips["schedule_relationship"] != CANCELED),
        key + ["pattern_id"],
    ].drop_duplicates(key)
    result = ran.merge(counts.reset_index(), on=key, how="left")
    for column in ["n_speeds", "n_error_speeds"]:
        result[column] = result[column].fillna(0).astype("int64")
    result["proportion_error_speeds"] = (
        result["n_error_speeds"] / result["n_speeds"].where(result["n_speeds"] > 0)
    ).astype(float)
    return result.sort_values(key, ignore_index=True)
