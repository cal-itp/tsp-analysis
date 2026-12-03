"""The day parts every metric reports over, and how times are put into them.

Day parts are hours of the clock: a time's day part is set by its clock hour,
whatever service date it belongs to, so a trip of one service date running
after midnight lands in Owl. Which time each metric reads differs; see
``tests/metrics/README.md``, "Day parts".
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# (name, first hour, last hour exclusive). Contiguous and covering 00:00 to
# 24:00, so every clock hour lands in exactly one
TIME_PERIODS = (
    ("Owl", 0, 4),
    ("Early AM", 4, 7),
    ("AM Peak", 7, 10),
    ("Midday", 10, 15),
    ("PM Peak", 15, 20),
    ("Evening", 20, 24),
)

# in clock order, so reported tables sort by the clock, not the alphabet
TIME_PERIOD_ORDER = [name for name, _, _ in TIME_PERIODS]

_HOUR_TO_PERIOD = np.array(
    [name for name, start, end in TIME_PERIODS for _ in range(start, end)], dtype=object
)
# for each clock hour, the hour its day part ends at
_HOUR_TO_PERIOD_END = np.array(
    [end for _, start, end in TIME_PERIODS for _ in range(start, end)], dtype="int64"
)


def day_part(times: pd.Series) -> pd.Categorical:
    """The day part of each time, as an ordered categorical; null stays null."""
    hours = times.dt.hour
    names = np.full(len(times), None, dtype=object)
    known = hours.notna().to_numpy()
    names[known] = _HOUR_TO_PERIOD[hours[known].astype("int64").to_numpy()]
    return pd.Categorical(names, categories=TIME_PERIOD_ORDER, ordered=True)


def split_by_day_part(starts: pd.Series, ends: pd.Series) -> pd.DataFrame:
    """Cut each interval [start, end) at day part boundaries.

    Returns one row per slice: ``interval`` (the position of its interval in
    the inputs), ``slice_start``, ``slice_end`` and ``time_period``. An interval
    inside one day part is one slice; one crossing a boundary is a slice per
    day part it covers. An empty interval (start equal to end) is one empty
    slice in the day part of its start.
    """
    start = starts.to_numpy(dtype="datetime64[ns]")
    end = ends.to_numpy(dtype="datetime64[ns]")
    interval = np.arange(len(start))
    pieces = []
    # every pass cuts each interval at the next boundary after its start, and
    # carries the rest into the next pass. A gap within a service date crosses
    # a handful of boundaries at most, so this ends in a few passes
    while len(interval):
        hours = pd.DatetimeIndex(start).hour.to_numpy()
        boundary = start.astype("datetime64[D]") + _HOUR_TO_PERIOD_END[hours].astype(
            "timedelta64[h]"
        )
        slice_end = np.minimum(end, boundary)
        pieces.append(
            pd.DataFrame(
                {
                    "interval": interval,
                    "slice_start": start,
                    "slice_end": slice_end,
                    "period_hour": hours,
                }
            )
        )
        more = end > boundary
        interval, start, end = interval[more], boundary[more], end[more]

    if not pieces:
        pieces.append(
            pd.DataFrame(
                {
                    "interval": np.array([], dtype="int64"),
                    "slice_start": np.array([], dtype="datetime64[ns]"),
                    "slice_end": np.array([], dtype="datetime64[ns]"),
                    "period_hour": np.array([], dtype="int64"),
                }
            )
        )
    slices = pd.concat(pieces, ignore_index=True)
    slices["time_period"] = pd.Categorical(
        _HOUR_TO_PERIOD[slices.pop("period_hour").to_numpy()],
        categories=TIME_PERIOD_ORDER,
        ordered=True,
    )
    return slices.sort_values(["interval", "slice_start"], ignore_index=True)
