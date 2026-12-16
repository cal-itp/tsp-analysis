"""The timepoints list: which stops are timed on which pattern.

A timepoints file is a CSV with one row per ``pattern_id`` and the ``stop_id``
timed on it. ``runbooks/timepoints/ecr_timepoints.sql`` produces one for ECR.
"""

from __future__ import annotations

import pandas as pd

from converters.validation import STOP_VISITS, TidesTables

TIMEPOINT_DTYPES = {"pattern_id": "string", "stop_id": "string"}
TIMEPOINT_COLUMNS = list(TIMEPOINT_DTYPES)


def read_timepoints(path: str) -> pd.DataFrame:
    """Read a timepoints CSV: one row per pattern and the stop timed on it.

    ``path`` can be local or anything fsspec opens, such as ``gs://``. Columns
    other than ``pattern_id`` and ``stop_id`` are ignored, and repeated rows are
    dropped.

    Raises:
        ValueError: if the file lacks ``pattern_id`` or ``stop_id``, or either
            is blank.
    """
    timepoints = pd.read_csv(path, dtype=str)
    missing = set(TIMEPOINT_COLUMNS) - set(timepoints.columns)
    if missing:
        raise ValueError(f"timepoints file {path} lacks columns {sorted(missing)}")
    timepoints = timepoints[TIMEPOINT_COLUMNS].astype(TIMEPOINT_DTYPES)
    if timepoints.isna().any().any():
        raise ValueError(f"timepoints file {path} has blank pattern_id or stop_id")
    return timepoints.drop_duplicates().reset_index(drop=True)


def attach_timepoints(tables: TidesTables, timepoints: pd.DataFrame) -> TidesTables:
    """Set ``stop_visits.timepoint`` from a timepoints list.

    On a pattern the list covers, a visit is a timepoint if its stop is listed
    for that pattern, and not one otherwise. On a pattern the list says nothing
    about, or a visit with no pattern, it stays unknown (null): a stop timed on
    one pattern is not thereby timed on another.
    """
    visits = tables.stop_visits
    listed = pd.MultiIndex.from_frame(
        timepoints[TIMEPOINT_COLUMNS].astype(TIMEPOINT_DTYPES)
    )
    covered = set(timepoints["pattern_id"])

    is_timepoint = pd.MultiIndex.from_frame(visits[["pattern_id", "stop_id"]]).isin(
        listed
    )
    on_covered = visits["pattern_id"].isin(covered).fillna(False).to_numpy(dtype=bool)

    flag = pd.array([pd.NA] * len(visits), dtype="boolean")
    flag[on_covered] = is_timepoint[on_covered]
    stop_visits = visits.assign(timepoint=flag)
    return TidesTables(STOP_VISITS.conform(stop_visits), tables.trips_performed)
