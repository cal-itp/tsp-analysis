"""On-time performance: how far off its schedule service arrived at timepoints.

The rules, and the evidence for them, are in ``docs/metric_rules.md``; the
tests are in ``tests/metrics/test_on_time_performance.py``. In short:

- the deviation is a bus's actual arrival at a timepoint less its scheduled
  arrival, late positive. Departure is never read
- every timepoint counts but the pattern's first. A skipped timepoint has no
  arrival: it counts as a scheduled visit, not an arrival, and is neither on
  time nor off it
- early is ``early_seconds`` or more ahead, late ``late_seconds`` or more
  behind; both inclusive
- the day part is the clock hour of the scheduled arrival
- per stop, proportions and percentiles are over the stop's arrivals. Pooled
  over a day part, every timepoint weighs the same: each arrival is weighted
  by one over the arrivals at its timepoint in that day part
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import pandas as pd

from converters.validation import TidesTables
from metrics._common import STOP, percentile_column, stop_visits, weighted_quantile
from metrics.day_parts import day_part

# what counts as early and late, in seconds off the scheduled arrival. Both
# inclusive: the transit industry's usual "one minute early, five late"
EARLY_SECONDS = 60
LATE_SECONDS = 5 * 60

FLAGS = ["early", "late", "not_on_time"]


class OnTimePerformance(NamedTuple):
    """On-time performance at both of its grains."""

    by_stop: pd.DataFrame  # TODO - is this used in output? if not, remove
    """One row per timepoint and day part: where along the line punctuality goes."""

    by_period: pd.DataFrame
    """One row per pattern and day part, every timepoint weighing the same."""


def calculate_on_time_performance(
    tables: TidesTables,
    *,
    early_seconds: int = EARLY_SECONDS,
    late_seconds: int = LATE_SECONDS,
    median_percentile: float = 0.5,
    upper_percentile: float = 0.8,
) -> OnTimePerformance:
    """On-time performance per timepoint and day part, and pooled per day part.

    Returns:
        An :class:`OnTimePerformance` pair. Both frames carry ``pattern_id``,
        ``time_period`` (an ordered categorical), ``n_timepoint_arrivals``,
        ``n_scheduled_visits`` (arrivals plus skips), the two percentiles of
        absolute deviation in seconds (named after the percentiles, e.g.
        ``p80_absolute_deviation_seconds``), ``proportion_early``,
        ``proportion_late``, ``proportion_not_on_time`` and
        ``schedule_adherence`` (one less the last). ``by_stop`` also carries
        ``scheduled_stop_sequence`` and ``stop_id``. A row whose visits were
        all skipped has ``n_timepoint_arrivals`` 0 and NaN for the rest.
        Visits of trips that did not run (``Missing``) are left out entirely.
    """
    visits = stop_visits(tables)
    # a trip that did not run was never due anywhere to be early or late at
    visits = visits.loc[
        visits["timepoint"]
        & ~visits["missing"]
        & ~visits["first_stop"]
        & visits["schedule_arrival_time"].notna()
    ].copy()

    arrived = visits["served"] & visits["actual_arrival_time"].notna()
    deviation = (
        (visits["actual_arrival_time"] - visits["schedule_arrival_time"])
        .dt.total_seconds()
        .where(arrived)
    )
    visits["arrived"] = arrived
    visits["absolute_deviation"] = deviation.abs()
    # 1.0 or 0.0 for an arrival, NaN for a skip, so means skip the skips
    visits["early"] = (deviation <= -early_seconds).astype(float).where(arrived)
    visits["late"] = (deviation >= late_seconds).astype(float).where(arrived)
    visits["not_on_time"] = np.fmax(visits["early"], visits["late"]).where(arrived)
    visits["time_period"] = day_part(visits["schedule_arrival_time"])

    percentiles = [median_percentile, upper_percentile]
    by_stop = _by_stop(visits, percentiles)
    by_period = _by_period(visits, percentiles)
    return OnTimePerformance(by_stop=by_stop, by_period=by_period)


def _counts(grouped) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "n_timepoint_arrivals": grouped["arrived"].sum().astype("int64"),
            "n_scheduled_visits": grouped.size().astype("int64"),
        }
    )


def _finish(summary: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    summary["schedule_adherence"] = 1 - summary["proportion_not_on_time"]
    summary = summary.reset_index()
    return summary.sort_values(keys, ignore_index=True)


def _by_stop(visits: pd.DataFrame, percentiles: list[float]) -> pd.DataFrame:
    keys = [*STOP, "time_period"]
    grouped = visits.groupby(keys, observed=True)
    summary = _counts(grouped)
    for percentile in percentiles:
        summary[percentile_column(percentile, "absolute_deviation_seconds")] = grouped[
            "absolute_deviation"
        ].quantile(percentile)
    for flag in FLAGS:
        summary[f"proportion_{flag}"] = grouped[flag].mean()
    return _finish(summary, keys)


def _by_period(visits: pd.DataFrame, percentiles: list[float]) -> pd.DataFrame:
    keys = ["pattern_id", "time_period"]
    # each timepoint's arrivals share a weight of one, so every timepoint with
    # an arrival in the day part weighs the same however many buses skipped it
    at_timepoint = visits.groupby(
        ["pattern_id", "scheduled_stop_sequence", "time_period"], observed=True
    )["arrived"].transform("sum")
    visits = visits.assign(weight=(1 / at_timepoint).where(visits["arrived"]))

    grouped = visits.groupby(keys, observed=True)
    summary = _counts(grouped)
    for percentile in percentiles:
        summary[percentile_column(percentile, "absolute_deviation_seconds")] = (
            grouped[["absolute_deviation", "weight"]].apply(
                lambda group, q=percentile: weighted_quantile(
                    group["absolute_deviation"], group["weight"], q
                )
            )
        ).astype(float)
    total_weight = grouped["weight"].sum()
    total_weight = total_weight.where(total_weight > 0)
    for flag in FLAGS:
        weighted = (
            (visits[flag] * visits["weight"])
            .groupby([visits[key] for key in keys], observed=True)
            .sum()
        )
        summary[f"proportion_{flag}"] = weighted / total_weight
    return _finish(summary, keys)
