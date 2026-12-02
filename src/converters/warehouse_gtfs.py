"""GTFS schedule data from the Cal-ITP warehouse, and attaching it to TIDES tables.

A source knows a scheduled trip only by its trip number: the APC's ``ext_trip_id``
(e.g. 4001100), which is GTFS ``trip_short_name``. GTFS ``trip_id`` is a separate
block-based id (``14120203-151-Blocks-Weekday-60``), and it is what TIDES
``trip_id_scheduled`` holds. The warehouse supplies, for each scheduled trip on
its service date:

- its GTFS trip id and pattern (the GTFS shape), by trip number, via
  ``get_trip_patterns``
- the stops it is scheduled to serve, in order, via ``get_trip_stops``
- pattern geometry and stop locations for maps, via ``get_shapes`` and
  ``get_stops``

``attach_patterns`` and ``attach_pattern_stops`` then fill those into the TIDES
tables a source converter produced.

Queries run through the BigQuery REST API (``api_method="QUERY"``, no Storage
API), so tests can record and replay them with pytest-vcr. SQL lives in
``templates/``; inputs are sorted before rendering so the same call always
issues the same SQL.
"""

from __future__ import annotations

import datetime
from collections.abc import Iterable
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
import shapely.wkt
from google.cloud import bigquery
from jinja2 import Environment, FileSystemLoader, StrictUndefined

from converters.schema import (
    DATE_DTYPE,
    IN_SERVICE,
    STOP_VISITS,
    TRIP_KEY,
    TRIPS_PERFORMED,
    TidesTables,
)

SAMTRANS_SCHEDULE_FEED = "Bay Area 511 SamTrans Schedule"

# bytes a single query may bill before BigQuery refuses it
MAX_BYTES_BILLED = 20 * 1024**3

TRIP_PATTERN_COLUMNS = [
    "service_date",
    "trip_short_name",
    "trip_id",
    "pattern_id",
    "route_id",
    "direction_id",
    "feed_key",
]
TRIP_STOP_COLUMNS = [
    "service_date",
    "trip_id",
    "stop_id",
    "scheduled_stop_sequence",
    "scheduled_arrival_sec",
    "scheduled_departure_sec",
]


# an empty list renders as ``null``: ``x in (null)`` matches nothing, where
# ``x in ()`` is a syntax error
def _sql_dates(values: Iterable) -> str:
    rendered = ", ".join(f"date '{v}'" for v in sorted({str(v) for v in values}))
    return rendered or "null"


def _sql_strings(values: Iterable) -> str:
    rendered = ", ".join(f"'{v}'" for v in sorted({str(v) for v in values}))
    return rendered or "null"


TEMPLATES = Environment(
    loader=FileSystemLoader(Path(__file__).parent / "templates"),
    undefined=StrictUndefined,
    keep_trailing_newline=True,
)
TEMPLATES.filters["sql_dates"] = _sql_dates
TEMPLATES.filters["sql_strings"] = _sql_strings


def _query(client: bigquery.Client, template: str, **params) -> pd.DataFrame:
    sql = TEMPLATES.get_template(template).render(**params)
    job = client.query(
        sql,
        job_config=bigquery.QueryJobConfig(maximum_bytes_billed=MAX_BYTES_BILLED),
        api_method="QUERY",
    )
    return job.to_dataframe(create_bqstorage_client=False)


def _as_date(series: pd.Series) -> pd.Series:
    return pd.Series(
        pd.to_datetime(series.astype(str)).dt.date, index=series.index
    ).astype(DATE_DTYPE)


def _dates(service_dates: Iterable) -> list[datetime.date]:
    return sorted({pd.Timestamp(d).date() for d in service_dates})


def get_feed_versions(
    client: bigquery.Client, *, feed_name: str, service_dates: Iterable
) -> pd.DataFrame:
    """The feed version in effect on each service date.

    Returns:
        One row per service date: ``service_date``, ``feed_key`` and
        ``feed_valid_from``.

    Raises:
        ValueError: if the feed has no version on some of the dates.
    """
    dates = _dates(service_dates)
    versions = _query(
        client, "feed_versions.sql", feed_name=feed_name, service_dates=dates
    )
    versions["service_date"] = _as_date(versions["service_date"])
    missing = set(dates) - set(versions["service_date"])
    if missing:
        raise ValueError(f"{feed_name} has no feed on {sorted(missing)}")
    return versions


def get_trip_patterns(
    client: bigquery.Client,
    *,
    feed_name: str,
    service_dates: Iterable,
    trip_short_names: Iterable[str],
) -> pd.DataFrame:
    """Each scheduled trip's GTFS trip id, pattern, route and direction, by trip number.

    Args:
        trip_short_names: trip numbers as the source knows them (for the APC,
            ``apc_samtrans.trip_numbers``).

    Returns:
        One row per (service_date, trip_short_name) the schedule has, with
        ``TRIP_PATTERN_COLUMNS``. A trip number the schedule does not have is
        absent.
    """
    versions = get_feed_versions(client, feed_name=feed_name, service_dates=service_dates)
    patterns = _query(
        client,
        "trip_patterns.sql",
        service_dates=versions["service_date"],
        feed_keys=versions["feed_key"],
        trip_short_names=trip_short_names,
    )
    # a feed key is only valid on its own dates
    patterns["service_date"] = _as_date(patterns["service_date"])
    patterns = patterns.merge(
        versions[["service_date", "feed_key"]], on=["service_date", "feed_key"]
    )
    return patterns[TRIP_PATTERN_COLUMNS].astype(
        {
            "trip_short_name": "string",
            "trip_id": "string",
            "pattern_id": "string",
            "route_id": "string",
            "direction_id": "Int64",
            "feed_key": "string",
        }
    ).reset_index(drop=True)


def get_trip_stops(
    client: bigquery.Client,
    *,
    feed_name: str,
    service_dates: Iterable,
    trip_ids: Iterable[str],
) -> pd.DataFrame:
    """Every stop each scheduled trip is scheduled to serve, from GTFS stop_times.

    Returns:
        One row per stop per (service_date, trip_id), with
        ``TRIP_STOP_COLUMNS``. ``scheduled_stop_sequence`` is GTFS
        ``stop_sequence``: increasing along the trip, not necessarily 1..n.
        ``scheduled_arrival_sec`` and ``scheduled_departure_sec`` are GTFS
        seconds from midnight on the service date, past 86400 for a trip
        that runs after midnight.
    """
    versions = get_feed_versions(client, feed_name=feed_name, service_dates=service_dates)
    stops = _query(
        client,
        "trip_stops.sql",
        feed_dates=versions.assign(service_date=versions["service_date"].astype(str))
        .sort_values("service_date")
        .to_dict("records"),
        service_dates=versions["service_date"],
        feed_keys=versions["feed_key"],
        feed_valid_froms=versions["feed_valid_from"].astype(str),
        trip_ids=trip_ids,
    )
    stops["service_date"] = _as_date(stops["service_date"])
    return stops[TRIP_STOP_COLUMNS].astype(
        {
            "trip_id": "string",
            "stop_id": "string",
            "scheduled_stop_sequence": "Int64",
            "scheduled_arrival_sec": "Int64",
            "scheduled_departure_sec": "Int64",
        }
    ).reset_index(drop=True)


def _linestring(points) -> shapely.LineString:
    # each point is WKT; a single point cannot make a line
    points = list(points) if points is not None else []
    if len(points) < 2:
        return shapely.LineString()
    return shapely.LineString([shapely.wkt.loads(p).coords[0] for p in points])


def get_shapes(
    client: bigquery.Client,
    *,
    feed_name: str,
    service_dates: Iterable,
    pattern_ids: Iterable[str],
) -> gpd.GeoDataFrame:
    """Each pattern's geometry: one row per pattern and feed version."""
    versions = get_feed_versions(client, feed_name=feed_name, service_dates=service_dates)
    shapes = _query(
        client,
        "shapes.sql",
        service_dates=versions["service_date"],
        feed_keys=versions["feed_key"],
        pattern_ids=pattern_ids,
    )
    geometry = gpd.GeoSeries(shapes["pt_array"].map(_linestring), crs=4326)
    return gpd.GeoDataFrame(
        shapes[["pattern_id", "feed_key"]].astype("string"), geometry=geometry
    )


def _point(value) -> shapely.Point:
    # the client returns GEOGRAPHY as WKT text
    return value if isinstance(value, shapely.Geometry) else shapely.wkt.loads(value)


def get_stops(
    client: bigquery.Client,
    *,
    feed_name: str,
    service_dates: Iterable,
    stop_ids: Iterable[str],
) -> gpd.GeoDataFrame:
    """Each stop's name and location, as of the latest service date it is on."""
    versions = get_feed_versions(client, feed_name=feed_name, service_dates=service_dates)
    stops = _query(
        client,
        "stops.sql",
        service_dates=versions["service_date"],
        feed_keys=versions["feed_key"],
        stop_ids=stop_ids,
    )
    geometry = gpd.GeoSeries(stops["pt_geom"].map(_point), crs=4326)
    return gpd.GeoDataFrame(
        {
            "stop_id": stops["stop_id"].astype("string"),
            "stop_name": stops["stop_name"].astype("string"),
            "stop_lat": geometry.y.to_numpy(),
            "stop_lon": geometry.x.to_numpy(),
            "feed_key": stops["feed_key"].astype("string"),
        },
        geometry=geometry,
    )


def attach_patterns(
    tables: TidesTables, trip_patterns: pd.DataFrame, trip_numbers: pd.Series
) -> TidesTables:
    """Set ``trip_id_scheduled`` and ``pattern_id`` on in-service trips.

    A performed trip matches a scheduled trip on (service_date, trip number =
    GTFS ``trip_short_name``), and takes its GTFS ``trip_id`` and pattern; its
    stop visits take the pattern too. A trip the schedule does not have keeps a
    null scheduled trip and pattern, as does every non-revenue trip.

    Args:
        trip_numbers: each performed trip's trip number, one per row of
            ``tables.trips_performed`` in order (for the APC,
            ``apc_samtrans.trip_numbers``).

    Raises:
        ValueError: if a trip number has more than one scheduled trip on a date.
    """
    patterns = trip_patterns[["service_date", "trip_short_name", "trip_id", "pattern_id"]]
    repeated = patterns.duplicated(["service_date", "trip_short_name"], keep=False)
    if repeated.any():
        numbers = sorted(patterns.loc[repeated, "trip_short_name"].unique())
        raise ValueError(f"trip numbers with more than one scheduled trip on a date: {numbers}")

    performed = tables.trips_performed.drop(columns=["trip_id_scheduled", "pattern_id"])
    trips = performed.assign(trip_short_name=trip_numbers.to_numpy()).merge(
        patterns.rename(columns={"trip_id": "trip_id_scheduled"}),
        on=["service_date", "trip_short_name"],
        how="left",
        validate="many_to_one",
    )
    in_service = trips["trip_type"] == IN_SERVICE
    for column in ("trip_id_scheduled", "pattern_id"):
        trips[column] = trips[column].where(in_service)
    trips = TRIPS_PERFORMED.conform(trips)

    key = list(TRIP_KEY)
    visits = tables.stop_visits.drop(columns="pattern_id").merge(
        trips[key + ["pattern_id"]], on=key, how="left", validate="many_to_one"
    )
    return TidesTables(STOP_VISITS.conform(visits), trips)


# GTFS stop time columns of get_trip_stops, and the TIDES column each becomes
SCHEDULE_SECONDS = {
    "scheduled_arrival_sec": "schedule_arrival_time",
    "scheduled_departure_sec": "schedule_departure_time",
}


def _schedule_times(visits: pd.DataFrame) -> pd.DataFrame:
    """Turn GTFS seconds into clock times where a visit has them.

    GTFS counts from midnight on the service date and keeps counting past 24:00,
    so adding the seconds to that midnight lands a 24:15 stop on 00:15 the next
    day. A visit with no GTFS time keeps whatever scheduled time it had.
    """
    visits = visits.copy()
    midnight = pd.to_datetime(visits["service_date"].astype(str))
    for seconds_column, time_column in SCHEDULE_SECONDS.items():
        seconds = visits[seconds_column].astype("Float64")
        gtfs = midnight + pd.to_timedelta(seconds.to_numpy("float64", na_value=float("nan")), unit="s")
        current = visits[time_column] if time_column in visits else pd.Series(pd.NaT, index=visits.index)
        visits[time_column] = gtfs.where(seconds.notna().to_numpy(), current)
    return visits.drop(columns=list(SCHEDULE_SECONDS))


def attach_pattern_stops(tables: TidesTables, trip_stops: pd.DataFrame) -> TidesTables:
    """Place each trip's visits on its scheduled stops, adding the ones it passed.

    For every performed trip with a pattern, against its scheduled trip's stops:

    - each served visit gets its ``scheduled_stop_sequence``. Repeat visits to a
      stop (a loop) match the stop's occurrences in order; a served stop not
      in the scheduled stops keeps a null one
    - every visit placed on a scheduled stop, served or skipped, takes its
      ``schedule_arrival_time`` and ``schedule_departure_time`` from GTFS:
      the stop time's seconds past midnight on the service date, so 24:15 is
      00:15 the next day. GTFS replaces the source's scheduled arrival there.
      A served stop off the pattern keeps the source's scheduled arrival and
      has no scheduled departure
    - each scheduled stop strictly between the first and last served stops
      that has no visit becomes a ``Skipped`` visit with no actual times. Stops before
      the first or after the last served stop are not added: whether the trip
      ran them at all is unknown
    - ``trip_stop_sequence`` is renumbered over served and skipped visits. A
      skipped stop sits just before the next served stop that is on the pattern

    Trips with no pattern, or whose scheduled trip has no stops here, are left
    as they were.
    """
    key = list(TRIP_KEY)
    trips = tables.trips_performed.loc[
        tables.trips_performed["pattern_id"].notna(), key + ["trip_id_scheduled"]
    ]
    scheduled = trip_stops.rename(columns={"trip_id": "trip_id_scheduled"})
    trips = trips.merge(
        scheduled[["service_date", "trip_id_scheduled"]].drop_duplicates(),
        on=["service_date", "trip_id_scheduled"],
    )

    visits = tables.stop_visits
    in_scope = pd.MultiIndex.from_frame(visits[key]).isin(
        pd.MultiIndex.from_frame(trips[key])
    )
    untouched = visits.loc[~in_scope]
    served = visits.loc[in_scope].merge(trips, on=key).sort_values(key + ["trip_stop_sequence"])

    # nth visit of a stop on a trip <-> nth occurrence of the stop in its schedule
    served["occurrence"] = served.groupby(key + ["stop_id"]).cumcount()
    plan = trips.merge(scheduled, on=["service_date", "trip_id_scheduled"])
    plan = plan.sort_values(key + ["scheduled_stop_sequence"])
    plan["occurrence"] = plan.groupby(key + ["stop_id"]).cumcount()

    served = served.drop(columns="scheduled_stop_sequence").merge(
        plan[key + ["stop_id", "occurrence", "scheduled_stop_sequence", *SCHEDULE_SECONDS]],
        on=key + ["stop_id", "occurrence"],
        how="left",
    )
    served["rank"] = served.groupby(key).cumcount()

    on_pattern = served.loc[served["scheduled_stop_sequence"].notna()]
    span = on_pattern.groupby(key)["scheduled_stop_sequence"].agg(["min", "max"]).reset_index()
    matched = pd.MultiIndex.from_frame(on_pattern[key + ["scheduled_stop_sequence"]])
    gaps = plan.merge(span, on=key)
    gaps = gaps.loc[
        (gaps["scheduled_stop_sequence"] > gaps["min"])
        & (gaps["scheduled_stop_sequence"] < gaps["max"])
        & ~pd.MultiIndex.from_frame(gaps[key + ["scheduled_stop_sequence"]]).isin(matched)
    ]

    # each skipped stop goes just before the next served stop on the pattern
    following = on_pattern[key + ["scheduled_stop_sequence", "rank"]].sort_values(
        "scheduled_stop_sequence"
    )
    gaps = pd.merge_asof(
        gaps.sort_values("scheduled_stop_sequence").astype({"scheduled_stop_sequence": "int64"}),
        following.astype({"scheduled_stop_sequence": "int64"}),
        on="scheduled_stop_sequence",
        by=key,
        direction="forward",
        allow_exact_matches=False,
    )
    pattern_of = tables.trips_performed.set_index(key)["pattern_id"]
    skipped = pd.DataFrame(
        {
            "service_date": gaps["service_date"],
            "trip_id_performed": gaps["trip_id_performed"],
            "scheduled_stop_sequence": gaps["scheduled_stop_sequence"],
            "pattern_id": pattern_of.reindex(
                pd.MultiIndex.from_frame(gaps[key])
            ).to_numpy(),
            "stop_id": gaps["stop_id"],
            "schedule_relationship": "Skipped",
            "rank": gaps["rank"],
            **{column: gaps[column] for column in SCHEDULE_SECONDS},
        }
    )

    served["order"] = 1
    skipped["order"] = 0
    placed = served if skipped.empty else pd.concat([served, skipped], ignore_index=True)
    placed = placed.sort_values(key + ["rank", "order", "scheduled_stop_sequence"], kind="stable")
    placed["trip_stop_sequence"] = placed.groupby(key).cumcount() + 1
    placed = _schedule_times(placed)

    parts = [
        STOP_VISITS.conform(frame.reindex(columns=STOP_VISITS.columns))
        for frame in (untouched, placed)
        if not frame.empty
    ]
    stop_visits = pd.concat(parts, ignore_index=True) if parts else STOP_VISITS.empty()
    return TidesTables(STOP_VISITS.conform(stop_visits), tables.trips_performed)
