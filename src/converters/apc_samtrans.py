"""SamTrans APC extract -> TIDES stop_visits and trips_performed.

The extract has one record per door event (or location ping) per bus. See
``tests/converters/README.md`` for the quirks behind each rule here; in short:

- a record's trip is ``ext_trip_id`` on the service date in
  ``transit_date_time``. Records with ``ext_trip_id`` 0 belong to no trip and are
  dropped
- each bus on a trip is its own performed trip. A trip run by one bus keeps
  ``ext_trip_id`` as its id; one run by several becomes ``<ext_trip_id>-<bus>``
- a trip is ``In service`` if any of its records is on a route at a stop, and
  ``Deadhead`` otherwise. Only records at a stop (``bs_id`` not 0) on a route
  become stop visits
- consecutive records at the same stop on one performed trip keep the latest
- a door event filed under two trips of the same bus (a turnaround) is the
  ending trip's arrival: the starting trip's visit gets no arrival time
- ``trip_stop_sequence`` is the order of a trip's visits by door open;
  ``actual_sequence`` is ignored, as it does not always advance
- ``sched_time`` equal to the record's own timestamp is a placeholder for an
  untimed stop. Otherwise only its clock time is meaningful: it is placed on
  the service date, and moved a day on if that is over 12 hours before the
  door opened

``trip_id_scheduled`` (the GTFS ``trip_id``), pattern, pattern position and
timepoint are filled later, from the warehouse and the timepoints list. The
warehouse matches a trip by its APC trip number, ``trip_numbers``, which is GTFS
``trip_short_name``.
"""

from __future__ import annotations

import os
from collections.abc import Iterable

import pandas as pd

from converters.schema import (
    IN_SERVICE,
    STOP_VISITS,
    TRIPS_PERFORMED,
    TidesTables,
    validate_tables,
)

NO_TRIP = "0"
NO_ROUTE = "0"
NO_STOP = "0"

# a scheduled time more than this before the door opened belongs to the next
# day: a trip listed under one service date calling after midnight
ROLLOVER = pd.Timedelta(hours=12)

TIMESTAMP_COLUMNS = (
    "apc_date_time",
    "sched_time",
    "transit_date_time",
    "open_date_time",
    "close_date_time",
)


def convert(
    paths: str | os.PathLike | Iterable[str | os.PathLike], *, route: str | None = None
) -> TidesTables:
    """Convert one or more APC extract CSVs, read together.

    Every file of a period must be converted in one call: the monthly extracts
    are cut at clock midnight, so a trip running past midnight on the last day
    of a month continues in the next month's file.

    ``paths`` can be local or anything fsspec opens, such as ``gs://``. With
    ``route``, only that route's records are converted (see ``filter_route``).
    """
    if isinstance(paths, (str, os.PathLike)):
        paths = [paths]
    raw = pd.concat(
        [pd.read_csv(path, dtype=str, keep_default_na=False) for path in paths],
        ignore_index=True,
    )
    return convert_frame(raw, route=route)


def convert_frame(raw: pd.DataFrame, *, route: str | None = None) -> TidesTables:
    """Convert APC records already read as strings (one row per record).

    With ``route``, only that route's records are converted (see
    ``filter_route``).
    """
    if route is not None:
        raw = filter_route(raw, route)
    records = _parse(raw.loc[raw["ext_trip_id"] != NO_TRIP])
    records = _assign_performed_trips(records)

    trips_performed = _trips_performed(records)
    stop_visits = _stop_visits(records)
    return validate_tables(
        TidesTables(
            STOP_VISITS.conform(stop_visits), TRIPS_PERFORMED.conform(trips_performed)
        )
    )


def filter_route(raw: pd.DataFrame, route: str) -> pd.DataFrame:
    """Keep the APC records on one route (``current_route_id``, e.g. 400 for ECR).

    Works on raw records, before trips are built, because a record's route is
    the bus's headsign at that moment: a trip number says only which trip the
    bus was signed on to. At every record the APC placed at a stop the two
    agree. Where they differ, the bus has cleared its headsign (route 0): an
    evening trip continuing past midnight under the next day's date, a pull-out,
    a stray sign-on. Dropping those records keeps them from becoming deadhead
    trips of the route, or a second bus on the next day's run of the same trip.
    """
    return raw.loc[raw["current_route_id"] == route]


def trip_numbers(trips_performed: pd.DataFrame) -> pd.Series:
    """Each performed trip's APC trip number (``ext_trip_id``), aligned to the rows.

    That is ``trip_id_performed`` without the ``-<bus>`` added when several buses
    ran the trip. APC trip numbers are all digits, so the first dash is that
    suffix. In GTFS the trip number is ``trip_short_name``.
    """
    return trips_performed["trip_id_performed"].str.split("-", n=1).str[0]


def filter_dates(tables: TidesTables, service_dates: Iterable) -> TidesTables:
    """Keep the performed trips on the given service dates, and their stop visits.

    Filters on service date, not clock date: a trip that runs past midnight is
    kept whole with the service date it started on.
    """
    wanted = {pd.Timestamp(d).date() for d in service_dates}
    on_date = tables.trips_performed["service_date"].isin(wanted)
    return _keep_trips(tables, on_date.fillna(False))


def _keep_trips(tables: TidesTables, keep: pd.Series) -> TidesTables:
    """Keep the performed trips ``keep`` marks, and their stop visits."""
    trips = tables.trips_performed.loc[keep.astype(bool)]
    keys = pd.MultiIndex.from_frame(trips[["service_date", "trip_id_performed"]])
    visit_keys = pd.MultiIndex.from_frame(
        tables.stop_visits[["service_date", "trip_id_performed"]]
    )
    visits = tables.stop_visits.loc[visit_keys.isin(keys)]
    return TidesTables(
        visits.reset_index(drop=True), trips.reset_index(drop=True)
    )


def _parse(raw: pd.DataFrame) -> pd.DataFrame:
    records = raw.copy()
    for column in TIMESTAMP_COLUMNS:
        records[column] = pd.to_datetime(records[column])
    records["service_date"] = records["transit_date_time"].dt.normalize()
    return records


def _assign_performed_trips(records: pd.DataFrame) -> pd.DataFrame:
    # the number of buses is counted per service date: a trip run by a
    # different bus each day is still one bus a day
    n_vehicles = records.groupby(["service_date", "ext_trip_id"])[
        "vehicle_id"
    ].transform("nunique")
    records["trip_id_performed"] = records["ext_trip_id"].where(
        n_vehicles == 1, records["ext_trip_id"] + "-" + records["vehicle_id"]
    )
    records["revenue_stop"] = (records["current_route_id"] != NO_ROUTE) & (
        records["bs_id"] != NO_STOP
    )
    return records


def _trips_performed(records: pd.DataFrame) -> pd.DataFrame:
    trips = (
        records.groupby(["service_date", "trip_id_performed"], sort=True)
        .agg(
            vehicle_id=("vehicle_id", "first"),
            in_service=("revenue_stop", "any"),
        )
        .reset_index()
    )
    trips["trip_type"] = trips["in_service"].map({True: IN_SERVICE, False: "Deadhead"})
    trips["schedule_relationship"] = trips["in_service"].map(
        {True: "Scheduled", False: None}
    )
    # the GTFS trip id comes from the warehouse
    trips["trip_id_scheduled"] = None
    trips["pattern_id"] = None
    trips["service_date"] = trips["service_date"].dt.date
    return trips


def _stop_visits(records: pd.DataFrame) -> pd.DataFrame:
    key = ["service_date", "trip_id_performed"]
    visits = records.loc[records["revenue_stop"]].sort_values(
        key + ["open_date_time", "close_date_time", "bs_id"], kind="stable"
    )

    # consecutive records at one stop: keep the latest (a final stop the APC
    # also filed under the bus's next trip, which really started later)
    next_stop = visits.groupby(key)["bs_id"].shift(-1)
    visits = visits.loc[visits["bs_id"] != next_stop].copy()

    visits["trip_stop_sequence"] = visits.groupby(key).cumcount() + 1

    # a door event filed under two of the same bus's trips: it ends one and
    # starts the other, and the bus never arrived as the starting trip
    door_event = ["vehicle_id", "open_date_time", "close_date_time", "bs_id"]
    shared = visits.groupby(door_event)["trip_id_performed"].transform("nunique") > 1
    starting = shared & (visits["trip_stop_sequence"] == 1)
    arrival = visits["open_date_time"].mask(starting)

    return pd.DataFrame(
        {
            "service_date": visits["service_date"].dt.date,
            "trip_id_performed": visits["trip_id_performed"],
            "trip_stop_sequence": visits["trip_stop_sequence"],
            "scheduled_stop_sequence": None,
            "pattern_id": None,
            "stop_id": visits["bs_id"],
            "timepoint": None,
            "schedule_arrival_time": _scheduled_arrival(visits),
            "actual_arrival_time": arrival,
            "actual_departure_time": visits["close_date_time"],
            "schedule_relationship": "Scheduled",
        }
    )


def _scheduled_arrival(visits: pd.DataFrame) -> pd.Series:
    clock = visits["sched_time"] - visits["sched_time"].dt.normalize()
    scheduled = visits["service_date"] + clock
    rolled = (visits["open_date_time"] - scheduled) > ROLLOVER
    scheduled = scheduled.mask(rolled, scheduled + pd.Timedelta(days=1))
    # an untimed stop carries the record's own timestamp as its sched_time
    return scheduled.mask(visits["sched_time"] == visits["apc_date_time"])
