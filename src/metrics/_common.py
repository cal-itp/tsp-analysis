"""What every metric does to the TIDES tables before it measures anything."""

from __future__ import annotations

import numpy as np
import pandas as pd

from converters.validation import IN_SERVICE, TRIP_KEY, TidesTables

SERVED = "Scheduled"
# a visit of a trip that did not run (a scheduled trip the source has no
# record of, converted as canceled)
MISSING = "Missing"

# a stop on a pattern; stop_id is fixed by the two and rides along
STOP = ["pattern_id", "scheduled_stop_sequence", "stop_id"]


def stop_visits(tables: TidesTables) -> pd.DataFrame:
    """The stop visits every metric starts from.

    Only visits of ``In service`` trips, and only those placed on a pattern
    stop: a visit with no ``pattern_id`` or ``scheduled_stop_sequence`` (a
    served stop off the trip's pattern) has nowhere to be reported.

    Adds ``served`` (the bus stopped: ``Scheduled``, not ``Skipped``),
    ``missing`` (the trip did not run: ``Missing``, as on a canceled trip) and
    ``first_stop`` (the visit is at its pattern's first stop, where no metric
    reports: arrival there is the end of the bus's layover).
    """
    key = list(TRIP_KEY)
    trips = tables.trips_performed
    in_service = trips.loc[trips["trip_type"] == IN_SERVICE, key].drop_duplicates()
    visits = tables.stop_visits.merge(in_service, on=key)
    visits = visits.loc[
        visits["pattern_id"].notna() & visits["scheduled_stop_sequence"].notna()
    ].copy()

    visits["served"] = (visits["schedule_relationship"] == SERVED).to_numpy(
        dtype=bool, na_value=False
    )
    visits["missing"] = (visits["schedule_relationship"] == MISSING).to_numpy(
        dtype=bool, na_value=False
    )
    visits["timepoint"] = visits["timepoint"].fillna(False).astype(bool)
    first = visits.groupby("pattern_id")["scheduled_stop_sequence"].transform("min")
    visits["first_stop"] = (visits["scheduled_stop_sequence"] == first).to_numpy(
        dtype=bool, na_value=False
    )
    return visits


def percentile_column(percentile: float, measure: str) -> str:
    """A percentile's column name, e.g. ``p80_travel_time_seconds``."""
    return f"p{percentile * 100:.0f}_{measure}"


def weighted_quantile(values: pd.Series, weights: pd.Series, q: float) -> float:
    """The linear quantile of weighted values; NaN if there are none.

    Sorted, value k sits at position (S_k - w_k) / (S_n - w_n), where S_k is the
    weight of values 1 to k, and q is interpolated between positions. With
    equal weights that is pandas' default (linear) quantile.
    """
    keep = values.notna().to_numpy()
    x = values.to_numpy(dtype=float)[keep]
    w = weights.to_numpy(dtype=float)[keep]
    if len(x) == 0:
        return np.nan
    if len(x) == 1:
        return float(x[0])
    order = np.argsort(x, kind="stable")
    x, w = x[order], w[order]
    before = np.cumsum(w) - w
    return float(np.interp(q, before / before[-1], x))
