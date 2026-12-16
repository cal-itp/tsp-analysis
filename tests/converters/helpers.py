"""Shared lookups for the converter tests.

These read the warehouse lookups the conversion fetched
(``ConvertedApc.trip_patterns`` and ``trip_stops``), never the tables under
test, so a test compares the converter against an independent account of the
same inputs. Any filtering of the raw APC records, and any conversion of GTFS
times, is done in the tests themselves, where it matters.

One trip goes by a different column in each source: APC ``ext_trip_id``,
GTFS ``trip_short_name``, and TIDES ``trip_id_performed`` (the
``ext_trip_id``, with ``-<vehicle_id>`` added when several buses ran it). The
converter matches ``ext_trip_id`` to ``trip_short_name``, so their values
compare directly. A stop is APC ``bs_id`` and GTFS and TIDES ``stop_id``.
"""

from __future__ import annotations

import pandas as pd

from converters import apc_samtrans
from converters.pipeline import ConvertedApc

# the APC's bs_id on a record not at a stop: a sign-on ping, or a bus still
# signed on to the trip after it ended. The converter makes no stop visit of
# one
NO_STOP = "0"


def gtfs_stop_times(converted: ConvertedApc) -> pd.DataFrame:
    """Every scheduled stop of every scheduled trip on the route that day:
    ``trip_stops`` with each trip's ``trip_short_name`` and ``pattern_id``."""
    return converted.trip_stops.merge(
        converted.trip_patterns[
            ["service_date", "trip_id", "trip_short_name", "pattern_id"]
        ],
        on=["service_date", "trip_id"],
    )


def gtfs_trip_short_names(converted: ConvertedApc) -> set[tuple]:
    """(service_date, trip_short_name) of every scheduled trip on the route that day."""
    patterns = converted.trip_patterns
    return set(zip(patterns["service_date"], patterns["trip_short_name"]))


def with_ext_trip_id(frame: pd.DataFrame) -> pd.DataFrame:
    """A TIDES table with the APC ``ext_trip_id`` each row's
    ``trip_id_performed`` was built from (it less any ``-<vehicle_id>``)."""
    return frame.assign(ext_trip_id=apc_samtrans.trip_numbers(frame).to_numpy())
