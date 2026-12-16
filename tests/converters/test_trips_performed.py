"""TIDES trips_performed, from the converter run on the sample.

The sample has every ECR trip on 2025-09-02 from the start of service to
about 08:30: 43 the schedule knows (one of them, 4001014, run by two buses)
and one renumbered to a number it does not (4009010, really 4001010). It
also has one trip on route 250, and two ECR trips on other service dates
(see ``tests/README.md``).
"""

from __future__ import annotations

import pandas as pd
import pytest

from converters.validation import validate_tables
from tests.converters.helpers import (
    NO_STOP,
    gtfs_stop_times,
    gtfs_trip_short_names,
    with_ext_trip_id,
)


@pytest.fixture(scope="module")
def trips_performed(converted) -> pd.DataFrame:
    validate_tables(converted.tables)
    return with_ext_trip_id(converted.tables.trips_performed)


@pytest.fixture(scope="module")
def apc_at_stops(raw_on_route) -> pd.DataFrame:
    """The APC's records at a stop.

    The converter makes trips only from a bus's records at a stop (the rest
    are APC artifacts), so the trip sets below count only these; in the
    sample, every trip also has records at a stop, so the sets would be the
    same without the filter. The time window in ``gtfs_only`` does depend on
    it: bus 804's run on 4001014 has records not at a stop until 21:47, which
    would stretch the window over the rest of the day.
    """
    return raw_on_route.loc[raw_on_route["bs_id"] != NO_STOP]


@pytest.fixture(scope="module")
def apc_trips(apc_at_stops) -> set[tuple]:
    """(service_date, ext_trip_id) of every trip the APC recorded."""
    return set(zip(apc_at_stops["service_date"], apc_at_stops["ext_trip_id"]))


@pytest.fixture(scope="module")
def gtfs_only(converted, apc_at_stops, apc_trips) -> set[tuple]:
    """(service_date, trip_short_name) of the scheduled trips the APC never
    recorded, scheduled wholly within the time the sample covers: outside it,
    a trip with no record is simply outside the sample."""
    times = apc_at_stops[["open_date_time", "close_date_time"]]
    covered_from, covered_to = times.min().min(), times.max().max()

    stops = gtfs_stop_times(converted)
    # GTFS times are seconds past midnight on the service date (past 86400
    # after midnight): as clock times, to compare with the APC's
    midnight = pd.to_datetime(stops["service_date"].astype(str))
    stops["departure"] = midnight + pd.to_timedelta(
        stops["scheduled_departure_sec"].astype("float64"), unit="s"
    )
    stops["arrival"] = midnight + pd.to_timedelta(
        stops["scheduled_arrival_sec"].astype("float64"), unit="s"
    )
    span = stops.groupby(["service_date", "trip_short_name"]).agg(
        first=("departure", "min"), last=("arrival", "max")
    )
    inside = span.loc[
        (span["first"] >= covered_from) & (span["last"] <= covered_to)
    ].index
    return set(inside) - apc_trips


def relationship_of(trips: pd.DataFrame, keys: set[tuple]) -> pd.Series:
    """Each listed trip's schedule_relationship, by (service_date, ext_trip_id).

    ``keys`` may come from the GTFS side, as (service_date, trip_short_name):
    the values are the same.
    """
    indexed = trips.set_index(["service_date", "ext_trip_id"])["schedule_relationship"]
    return indexed.loc[sorted(keys)]


class TestTripsPerformed:
    def test_number_of_scheduled_trip_ids(
        self, trips_performed, converted, apc_trips, gtfs_only
    ):
        """
        Check number of scheduled trip ids:
        n distinct trip_id_scheduled in output TIDES  = total trip_ids on route in samtrans GTFS Schedule
        """
        # the SamTrans schedule's trips on the route that the sample covers:
        # those the APC recorded (ext_trip_id = trip_short_name), and those
        # scheduled wholly within the sample's time with no APC record.
        # 4001014's two buses share one trip_id_scheduled
        in_apc_and_gtfs = apc_trips & gtfs_trip_short_names(converted)
        assert trips_performed["trip_id_scheduled"].nunique() == len(
            in_apc_and_gtfs
        ) + len(gtfs_only)

    def test_number_of_actual_trips(self, trips_performed, apc_at_stops, gtfs_only):
        """
        Check correct number of actual trips:
        n rows
            = n distinct trip_id_performed in the output tides data
            = (n distinct vehicle_id + ext_trip_ids in apc data + n trip_ids in GTFS Schedule that are not present in apc data)
        """
        # an APC trip id is a bus's run on a trip number: 4001014, run by two
        # buses, is two (4001014-804 and 4001014-814)
        apc_bus_runs = set(
            zip(
                apc_at_stops["service_date"],
                apc_at_stops["ext_trip_id"],
                apc_at_stops["vehicle_id"],
            )
        )
        assert len(trips_performed) == trips_performed["trip_id_performed"].nunique()
        assert len(trips_performed) == len(apc_bus_runs) + len(gtfs_only)

    def test_no_trips_from_another_route(self, trips_performed, raw):
        """No trips are present in output TIDES whose route id in APC does not match the requested rouute id"""
        other_routes = set(raw.loc[raw["current_route_id"] != "400", "ext_trip_id"]) - {
            "0"
        }
        assert other_routes  # the sample has a route 250 trip to leave out
        assert not set(trips_performed["ext_trip_id"]) & other_routes

    def test_trips_in_apc_and_gtfs_are_scheduled(
        self, trips_performed, converted, apc_trips
    ):
        """Trips from samtrans apc data are marked as schedule_relationship=scheduled"""
        both = apc_trips & gtfs_trip_short_names(converted)
        assert both
        assert set(relationship_of(trips_performed, both)) == {"Scheduled"}

    def test_trips_only_in_gtfs_are_canceled(self, trips_performed, gtfs_only):
        """Trips from only gtfs are marked as schedule_relationship=cancelled"""
        assert gtfs_only
        assert set(relationship_of(trips_performed, gtfs_only)) == {"Canceled"}

    def test_trips_only_in_apc_are_added(self, trips_performed, converted, apc_trips):
        """Trips from only APC are marked as schedule_relationship=added"""
        apc_only = apc_trips - gtfs_trip_short_names(converted)
        assert {number for _, number in apc_only} == {"4009010"}
        assert set(relationship_of(trips_performed, apc_only)) == {"Added"}

    def test_no_trips_on_the_route_gives_empty_output(self, converted_no_route):
        """No trips in apc or gtfs on route = empty output"""
        assert converted_no_route.tables.trips_performed.empty
