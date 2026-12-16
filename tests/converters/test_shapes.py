"""The pattern shapes the converter fetches for maps and distances, on the sample."""

from __future__ import annotations

import geopandas as gpd
import pytest

from tests.converters.helpers import gtfs_stop_times
from utils.geometry import PROJECTED_CRS

# how far a stop may sit from its pattern's shape, in metres
MAX_STOP_OFFSET_M = 20


@pytest.fixture(scope="module")
def shapes(converted) -> gpd.GeoDataFrame:
    return converted.shapes


class TestShapes:
    def test_one_per_pattern_scheduled_on_the_route(self, shapes, converted):
        """One entry per shape id in gtfs schedule on route"""
        assert not shapes.duplicated(["pattern_id", "feed_key"]).any()
        assert set(shapes["pattern_id"]) == set(converted.trip_patterns["pattern_id"])

    def test_every_scheduled_stop_is_near_its_shape(self, shapes, converted):
        """Stops are within 20m of shape (in the test set, the biggest gap is 30m)"""
        pattern_stops = gtfs_stop_times(converted)[
            ["pattern_id", "stop_id"]
        ].drop_duplicates()
        points = converted.stops.to_crs(PROJECTED_CRS).set_index("stop_id").geometry
        lines = shapes.to_crs(PROJECTED_CRS).set_index("pattern_id").geometry
        offsets = pattern_stops.assign(
            offset=[
                lines[pattern].distance(points[stop])
                for pattern, stop in zip(
                    pattern_stops["pattern_id"], pattern_stops["stop_id"]
                )
            ]
        )
        far = offsets.loc[offsets["offset"] > MAX_STOP_OFFSET_M]
        assert (
            far.empty
        ), f"stops more than {MAX_STOP_OFFSET_M} m off their shape:\n{far}"

    def test_no_trips_on_the_route_gives_empty_output(self, converted_no_route):
        """Bad route id = empty file"""
        assert converted_no_route.shapes.empty
