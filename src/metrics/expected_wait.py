"""Expected and excess wait: how long a rider turning up at random waits, by day part.

The rules, and the evidence for them, are in ``docs/metric_rules.md``; the
tests are in ``tests/metrics/test_expected_wait.py``. In short:

- a headway is the gap between two buses' arrivals at a stop, within a service
  date and pattern. Visits at a stop are taken in scheduled-arrival order, and
  every two in a row make a scheduled headway
- a headway is measured only if both visits were served. A skip means nobody
  boarded or alighted, not that no bus came, so a gap across it is unknown
- a trip that did not run (its visits ``Missing``, as on a canceled trip) is
  still in the schedule, so its scheduled headways count, but no bus came: the
  measured gap runs across it, from the bus before to the bus after, and is
  held against the scheduled headway after the bus before
- within a run of served visits, actual arrivals pair in the order the buses
  came and scheduled ones in scheduled order, so a bus passing another never
  makes a negative headway
- a gap is split across day parts by the time it covers: measured gaps on the
  actual clock, scheduled gaps on the scheduled one. A rider waits out what is
  left of the gap, so over a slice [s, e) of a gap [a, b) the waiting is
  ((b - s)^2 - (b - e)^2) / 2, and the expected wait is total waiting over
  total time covered
- with ``gap_day_part="start"`` (the subtask's rule), a gap instead goes
  whole to the day part of the hour it opens in: the first bus's arrival,
  actual or scheduled
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd

from converters.validation import TidesTables
from metrics._common import STOP, stop_visits
from metrics.day_parts import TIME_PERIOD_ORDER, day_part, split_by_day_part

# where headways are paired: never across service dates or patterns
AT_STOP = ["service_date", *STOP]

GRAIN = [*STOP, "time_period"]

COLUMNS = [
    *GRAIN,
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


def calculate_expected_wait(
    tables: TidesTables, *, gap_day_part: Literal["split", "start"] = "split"
) -> pd.DataFrame:
    """Expected and excess wait per stop and day part.

    Every pattern stop but the first is reported, timepoint or not. Service
    dates are pooled.

    ``gap_day_part`` is how a gap is put in day parts: ``"split"`` cuts it at
    day part boundaries by the time it covers; ``"start"`` puts it whole in
    the day part of the hour it opens in, as ``subtasks/other_metrics`` does.
    The counts and averages below are then over whole gaps.

    Returns:
        One row per stop and day part that a scheduled or measured gap covers:
        ``pattern_id``, ``scheduled_stop_sequence``, ``stop_id``,
        ``time_period`` (an ordered categorical), and

        - ``n_headways`` and ``n_scheduled_headways``: gaps with a slice in the
          day part, so a gap crossing a boundary counts in both
        - mean, median and max of the measured gaps' whole lengths, and mean
          and median of the scheduled ones, in seconds
        - ``scheduled_expected_wait_seconds`` and ``rt_expected_wait_seconds``:
          the average remaining wait over the gaps' slices
        - ``excess_wait_seconds``: realtime less scheduled
        - ``percent_time_excess_wait``: the share of the covered time in which
          a rider would wait longer than scheduled, the first
          ``max(H - S, 0)`` seconds of each gap H against its scheduled gap S

        A stop and day part with scheduled headways but none measured has
        ``n_headways`` 0 and NaN for everything measured.
    """
    if gap_day_part not in ("split", "start"):
        raise ValueError(
            f'gap_day_part must be "split" or "start", not {gap_day_part!r}'
        )
    visits = stop_visits(tables)
    visits = visits.loc[
        ~visits["first_stop"] & visits["schedule_arrival_time"].notna()
    ].sort_values([*AT_STOP, "schedule_arrival_time"], ignore_index=True)

    scheduled = _summarise(
        _slices(_scheduled_gaps(visits), gap_day_part),
        count="n_scheduled_headways",
        mean="mean_scheduled_headway_seconds",
        median="median_scheduled_headway_seconds",
        wait="scheduled_expected_wait_seconds",
    )
    measured_slices = _slices(_measured_gaps(visits), gap_day_part)
    measured = _summarise(
        measured_slices,
        count="n_headways",
        mean="mean_rt_headway_seconds",
        median="median_rt_headway_seconds",
        wait="rt_expected_wait_seconds",
        maximum="max_rt_headway_seconds",
        excess_share="percent_time_excess_wait",
    )

    result = measured.join(scheduled, how="outer").reset_index()
    result["time_period"] = pd.Categorical(
        result["time_period"], categories=TIME_PERIOD_ORDER, ordered=True
    )
    for count in ["n_headways", "n_scheduled_headways"]:
        result[count] = result[count].fillna(0).astype("int64")
    result["excess_wait_seconds"] = (
        result["rt_expected_wait_seconds"] - result["scheduled_expected_wait_seconds"]
    )
    for column in COLUMNS[6:]:
        result[column] = result[column].astype(float)
    return result[COLUMNS].sort_values(GRAIN, ignore_index=True)


def _scheduled_gaps(visits: pd.DataFrame) -> pd.DataFrame:
    """Every two visits in a row at a stop, in scheduled order: [start, end)."""
    following = visits.groupby(AT_STOP, observed=True, dropna=False)[
        "schedule_arrival_time"
    ].shift(-1)
    gaps = visits.loc[following.notna(), STOP].copy()
    gaps["start"] = visits.loc[following.notna(), "schedule_arrival_time"]
    gaps["end"] = following.dropna()
    return gaps.reset_index(drop=True)


def _measured_gaps(visits: pd.DataFrame) -> pd.DataFrame:
    """The gaps between consecutive served visits, in the order buses came.

    Also carries ``scheduled_seconds``, the scheduled gap each is paired with:
    from the scheduled arrival of the bus opening it (in scheduled order) to
    the next scheduled arrival at the stop, run or not. With no trip missing
    between, that is the next served bus's.
    """
    # the next scheduled arrival at the stop, over every visit in the schedule
    visits = visits.assign(
        scheduled_end=visits.groupby(AT_STOP, observed=True, dropna=False)[
            "schedule_arrival_time"
        ].shift(-1)
    )
    measured = visits["served"] & visits["actual_arrival_time"].notna()
    # a run is a stretch of served visits at one stop with no skip between. A
    # trip that did not run does not break it: no bus came, and the gap runs
    # on to the next bus. Numbering breaks over the whole sorted frame keeps
    # runs apart across stops as well, since the grouping below includes the
    # stop
    breaks = ~measured & ~visits["missing"]
    visits = visits.assign(run=breaks.cumsum())[measured]
    run = [*AT_STOP, "run"]

    # scheduled arrivals are already in scheduled order within a run
    visits = visits.assign(position=visits.groupby(run, dropna=False).cumcount())
    scheduled = visits[[*run, "position", "schedule_arrival_time", "scheduled_end"]]
    actual = visits.sort_values([*run, "actual_arrival_time"])[
        [*run, "actual_arrival_time"]
    ]
    actual = actual.assign(position=actual.groupby(run, dropna=False).cumcount())
    paired = scheduled.merge(actual, on=[*run, "position"])

    by_run = paired.groupby(run, dropna=False)
    paired["end"] = by_run["actual_arrival_time"].shift(-1)
    gaps = paired.loc[paired["end"].notna()]
    return pd.DataFrame(
        {
            **{column: gaps[column].to_numpy() for column in STOP},
            "start": gaps["actual_arrival_time"].to_numpy(),
            "end": gaps["end"].to_numpy(),
            "scheduled_seconds": (gaps["scheduled_end"] - gaps["schedule_arrival_time"])
            .dt.total_seconds()
            .to_numpy(),
        }
    ).astype({column: visits[column].dtype for column in STOP})


def _slices(gaps: pd.DataFrame, gap_day_part: str) -> pd.DataFrame:
    """Each gap cut at day part boundaries, with what a rider waits in each slice.

    With ``gap_day_part="start"``, each gap is one slice, in the day part of
    its start.

    Adds per slice: ``gap`` (the gap's position), ``gap_seconds`` (its whole
    length), ``covered`` and ``waiting`` (seconds, and seconds squared over two),
    and, for measured gaps, ``over_long`` (seconds of the slice inside the gap's
    first ``max(H - S, 0)`` seconds).
    """
    if gap_day_part == "start":
        slices = pd.DataFrame(
            {
                "interval": range(len(gaps)),
                "slice_start": gaps["start"].to_numpy(),
                "slice_end": gaps["end"].to_numpy(),
                "time_period": day_part(gaps["start"]),
            }
        )
    else:
        slices = split_by_day_part(gaps["start"], gaps["end"])
    gap = gaps.iloc[slices["interval"].to_numpy()].reset_index(drop=True)

    start, end = gap["start"], gap["end"]
    s, e = slices["slice_start"], slices["slice_end"]
    seconds = lambda delta: delta.dt.total_seconds()  # noqa: E731

    out = gap[STOP].copy()
    out["time_period"] = slices["time_period"]
    out["gap"] = slices["interval"]
    out["gap_seconds"] = seconds(end - start)
    out["covered"] = seconds(e - s)
    out["waiting"] = (seconds(end - s) ** 2 - seconds(end - e) ** 2) / 2
    if "scheduled_seconds" in gap:
        over_long = (out["gap_seconds"] - gap["scheduled_seconds"]).clip(lower=0)
        over_until = start + pd.to_timedelta(over_long, unit="s")
        out["over_long"] = seconds(np.minimum(e, over_until) - s).clip(lower=0)
    return out


def _summarise(
    slices: pd.DataFrame,
    *,
    count: str,
    mean: str,
    median: str,
    wait: str,
    maximum: str | None = None,
    excess_share: str | None = None,
) -> pd.DataFrame:
    """One row per stop and day part, from the slices of its gaps.

    A gap has at most one slice per day part, so the slices of a row are its
    gaps, one each.
    """
    grouped = slices.groupby(GRAIN, observed=True)
    summary = pd.DataFrame(
        {
            count: grouped.size(),
            mean: grouped["gap_seconds"].mean(),
            median: grouped["gap_seconds"].median(),
        }
    )
    if maximum:
        summary[maximum] = grouped["gap_seconds"].max()
    covered = grouped["covered"].sum()
    covered = covered.where(covered > 0)
    summary[wait] = grouped["waiting"].sum() / covered
    if excess_share:
        summary[excess_share] = grouped["over_long"].sum() / covered
    return summary
