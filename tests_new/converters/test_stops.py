"""The stops the converter fetches for maps and distances, on the sample."""

from __future__ import annotations

import geopandas as gpd
import pytest

from tests_new.converters.helpers import NO_STOP, gtfs_stop_times


@pytest.fixture(scope="module")
def stops(converted) -> gpd.GeoDataFrame:
    return converted.stops


@pytest.fixture(scope="module")
def route_stop_ids(converted) -> set[str]:
    """Every stop a scheduled trip on the route serves, from GTFS stop_times."""
    return set(gtfs_stop_times(converted)["stop_id"])


class TestStops:
    def test_one_per_stop_scheduled_on_the_route(self, stops, route_stop_ids):
        """One stop in output TIDES per stop in gtfs-schedule on route"""
        assert not stops["stop_id"].duplicated().any()
        assert route_stop_ids <= set(stops["stop_id"])

    def test_no_stop_off_the_route(self, stops, route_stop_ids):
        """No stops in output TIDES from stops not on route in gtfs"""
        assert set(stops["stop_id"]) <= route_stop_ids

    def test_every_apc_stop_id_is_a_stop(self, stops, raw_on_route):
        """Stop ids in output TIDES are all present in the apc data"""
        # bs_id NO_STOP marks a record not at a stop: it is no stop id
        apc_stop_ids = set(raw_on_route["bs_id"]) - {NO_STOP}
        assert apc_stop_ids <= set(stops["stop_id"])

    def test_no_trips_on_the_route_gives_empty_output(self, converted_no_route):
        """Bad route id = empty file"""
        assert converted_no_route.stops.empty
