"""The whole APC -> TIDES conversion, as one call.

``runbooks/convert_apc.py`` runs it from the command line; tests run it on a
sample extract against recorded warehouse traffic. Steps:

1. convert the APC records (``apc_samtrans``), keeping one route if asked,
   then only the service dates asked for
2. match each trip to its GTFS trip and pattern, place its visits on the
   scheduled stops, and add the route's scheduled trips with no APC record as
   canceled (``warehouse_gtfs``)
3. mark timepoints, if a timepoints list is given
4. fetch shapes and stops, and fill ``stop_visits.distance``
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import NamedTuple

import geopandas as gpd
import pandas as pd
from google.cloud import bigquery

from converters import apc_samtrans, warehouse_gtfs
from converters.timepoints import attach_timepoints
from converters.validation import IN_SERVICE, TidesTables


class ConvertedApc(NamedTuple):
    """The TIDES tables and everything fetched or set aside on the way."""

    tables: TidesTables
    shapes: gpd.GeoDataFrame
    stops: gpd.GeoDataFrame
    # the trips left out as APC artifacts (``apc_samtrans.convert_with_report``)
    dropped_trips: pd.DataFrame
    # the warehouse lookups the tables were built from
    trip_patterns: pd.DataFrame
    trip_stops: pd.DataFrame


def _empty_geo(columns: list[str]) -> gpd.GeoDataFrame:
    frame = pd.DataFrame({column: pd.Series(dtype="string") for column in columns})
    return gpd.GeoDataFrame(
        frame, geometry=gpd.GeoSeries([], dtype="geometry", crs=4326)
    )


def convert_apc(
    raw: pd.DataFrame,
    client: bigquery.Client,
    *,
    feed_name: str = warehouse_gtfs.SAMTRANS_SCHEDULE_FEED,
    route: str | None = None,
    service_dates: Iterable | None = None,
    timepoints: pd.DataFrame | None = None,
) -> ConvertedApc:
    """Convert raw APC records (``apc_samtrans.read_extract``) to TIDES.

    Args:
        route: keep only this APC route's records (``current_route_id``).
        service_dates: keep only the trips on these service dates.
        timepoints: a ``pattern_id, stop_id`` list (``timepoints.read_timepoints``).

    With no trips left after the filters, the tables, shapes and stops come
    back empty and the warehouse is not queried.
    """
    tables, dropped = apc_samtrans.convert_with_report(raw, route=route)
    if service_dates is not None:
        dates = {pd.Timestamp(d).date() for d in service_dates}
        tables = apc_samtrans.filter_dates(tables, dates)
        dropped = dropped.loc[dropped["service_date"].isin(dates)]

    if tables.trips_performed.empty:
        return ConvertedApc(
            tables,
            shapes=_empty_geo(["pattern_id", "feed_key"]),
            stops=_empty_geo(["stop_id", "stop_name", "feed_key"]),
            dropped_trips=dropped,
            trip_patterns=pd.DataFrame(columns=warehouse_gtfs.TRIP_PATTERN_COLUMNS),
            trip_stops=pd.DataFrame(columns=warehouse_gtfs.TRIP_STOP_COLUMNS),
        )

    trips = tables.trips_performed
    trip_numbers = apc_samtrans.trip_numbers(trips)
    in_service = trip_numbers[trips["trip_type"] == IN_SERVICE].unique()
    lookup = dict(
        client=client, feed_name=feed_name, service_dates=trips["service_date"].unique()
    )

    # every trip on the APC trips' routes, so the ones it has no record of can
    # be added as canceled
    trip_patterns = warehouse_gtfs.get_trip_patterns(
        **lookup, trip_short_names=in_service, whole_routes=True
    )
    tables = warehouse_gtfs.attach_patterns(tables, trip_patterns, trip_numbers)
    # stops for every scheduled trip on the routes: the recorded ones and the
    # canceled ones alike, in the one query
    trip_stops = warehouse_gtfs.get_trip_stops(
        **lookup, trip_ids=trip_patterns["trip_id"].dropna().unique()
    )
    tables = warehouse_gtfs.attach_pattern_stops(tables, trip_stops)
    tables = warehouse_gtfs.attach_canceled_trips(
        tables, trip_patterns, trip_stops, trip_numbers
    )
    if timepoints is not None:
        tables = attach_timepoints(tables, timepoints)

    pattern_ids = tables.trips_performed["pattern_id"].dropna().unique()
    shapes = warehouse_gtfs.get_shapes(**lookup, pattern_ids=pattern_ids)
    stops = warehouse_gtfs.get_stops(
        **lookup, stop_ids=tables.stop_visits["stop_id"].unique()
    )
    # distance along the shape from each served stop to the previous one
    tables = warehouse_gtfs.attach_distances(tables, trip_patterns, shapes, stops)
    return ConvertedApc(tables, shapes, stops, dropped, trip_patterns, trip_stops)
