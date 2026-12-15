"""The metrics, run on the sample's TIDES tables (``data/tides/``).

Each test module's fixture runs its metric once on the whole sample.
``pattern_stops`` and ``shape_metres`` give the tests the pattern layout and
the distance along each shape between two stops, worked out from GTFS rather
than from the tables' ``distance`` column.
"""

from __future__ import annotations

import pandas as pd
import pytest

from converters.schema import TidesTables
from tests_new import sample
from utils.geometry import PROJECTED_CRS

METRES_PER_MILE = 1609.344


@pytest.fixture(scope="module")
def tables() -> TidesTables:
    return sample.read_tides()


@pytest.fixture(scope="module")
def pattern_stops(tables) -> pd.DataFrame:
    """Each pattern's stops in order: pattern_id, scheduled_stop_sequence,
    stop_id, timepoint."""
    visits = tables.stop_visits.dropna(subset=["pattern_id", "scheduled_stop_sequence"])
    return (
        visits[["pattern_id", "scheduled_stop_sequence", "stop_id", "timepoint"]]
        .drop_duplicates(["pattern_id", "scheduled_stop_sequence"])
        .sort_values(["pattern_id", "scheduled_stop_sequence"], ignore_index=True)
    )


@pytest.fixture(scope="module")
def shape_metres():
    """``shape_metres(pattern_id, from_stop, to_stop)``: metres along the
    pattern's shape between where the two stops project onto it."""
    lines = sample.read_shapes().to_crs(PROJECTED_CRS).set_index("pattern_id").geometry
    points = sample.read_stops().to_crs(PROJECTED_CRS).set_index("stop_id").geometry

    def between(pattern_id: str, from_stop: str, to_stop: str) -> float:
        line = lines[pattern_id]
        return line.project(points[to_stop]) - line.project(points[from_stop])

    return between
