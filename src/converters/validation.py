"""The TIDES tables every converter produces and every metric reads.

``stop_visits`` (one row per performed trip at a stop) and ``trips_performed``
(one row per vehicle trip), with only the columns this project uses. Names,
types, keys, required fields and enumerations are copied from the TIDES spec
(https://tides-transit.org). Datetimes are naive local (Pacific) clock times;
``service_date`` is an Arrow ``date32``.

Validation catches what the metrics would get wrong without failing: repeated
rows, values outside the enumerations they filter on, nulls in key fields, and
stop visits without a trip.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import NamedTuple

import pandas as pd
import pyarrow as pa

DATE_DTYPE = pd.ArrowDtype(pa.date32())
STRING = pd.StringDtype()
INTEGER = pd.Int64Dtype()
BOOLEAN = pd.BooleanDtype()
DATETIME = "datetime64[ns]"

IN_SERVICE = "In service"


@dataclass(frozen=True)
class TidesTable:
    name: str
    dtypes: dict[str, object]
    """Every column the table must have, in order, at its dtype."""
    primary_key: tuple[str, ...]
    required: tuple[str, ...]
    """Columns besides the primary key that may not be null."""
    enums: dict[str, frozenset[str]]
    optional: dict[str, object] = field(default_factory=dict)
    """Columns a later converter step may add."""

    @property
    def columns(self) -> tuple[str, ...]:
        return tuple(self.dtypes)

    def empty(self) -> pd.DataFrame:
        return pd.DataFrame({c: pd.Series(dtype=d) for c, d in self.dtypes.items()})

    def conform(self, frame: pd.DataFrame) -> pd.DataFrame:
        """The table's columns, then any optional ones present, at their dtypes.

        Other columns are dropped. Raises ValueError if a column is missing.
        """
        missing = [c for c in self.columns if c not in frame.columns]
        if missing:
            raise ValueError(f"{self.name} is missing columns {missing}")
        dtypes = self.dtypes | {c: d for c, d in self.optional.items() if c in frame}
        return frame[list(dtypes)].astype(dtypes).reset_index(drop=True)


STOP_VISITS = TidesTable(
    name="stop_visits",
    dtypes={
        "service_date": DATE_DTYPE,
        "trip_id_performed": STRING,
        "trip_stop_sequence": INTEGER,
        "scheduled_stop_sequence": INTEGER,
        "pattern_id": STRING,
        "stop_id": STRING,
        "timepoint": BOOLEAN,
        "schedule_arrival_time": DATETIME,
        "schedule_departure_time": DATETIME,
        "actual_arrival_time": DATETIME,
        "actual_departure_time": DATETIME,
        "schedule_relationship": STRING,
    },
    primary_key=("service_date", "trip_id_performed", "trip_stop_sequence"),
    required=(),
    enums={
        "schedule_relationship": frozenset({"Scheduled", "Skipped", "Missing", "Added"})
    },
    # metres from the previous served stop (warehouse_gtfs.attach_distances)
    optional={"distance": INTEGER},
)

TRIPS_PERFORMED = TidesTable(
    name="trips_performed",
    dtypes={
        "service_date": DATE_DTYPE,
        "trip_id_performed": STRING,
        "vehicle_id": STRING,
        "trip_id_scheduled": STRING,
        "pattern_id": STRING,
        "trip_type": STRING,
        "schedule_relationship": STRING,
    },
    primary_key=("service_date", "trip_id_performed"),
    required=("vehicle_id",),
    enums={
        "trip_type": frozenset(
            {
                "In service",
                "Deadhead",
                "Layover",
                "Pullout",
                "Pullin",
                "Extra Pullout",
                "Extra Pullin",
                "Deadhead To Layover",
                "Deadhead From Layover",
                "Other not in service",
            }
        ),
        "schedule_relationship": frozenset(
            {"Scheduled", "Canceled", "Added", "Duplicated", "Unscheduled"}
        ),
    },
)

# a stop visit belongs to the performed trip with the same key
TRIP_KEY = ("service_date", "trip_id_performed")


class TidesTables(NamedTuple):
    stop_visits: pd.DataFrame
    trips_performed: pd.DataFrame


def validate_tables(tables: TidesTables) -> TidesTables:
    """Check conformed tables, and hand them back.

    Raises ValueError on a null in a primary key or required column, a
    repeated primary key, a value outside a TIDES enumeration, or a stop visit
    whose trip is not in trips_performed.
    """
    for frame, table in [
        (tables.stop_visits, STOP_VISITS),
        (tables.trips_performed, TRIPS_PERFORMED),
    ]:
        nulls = [
            c for c in (*table.primary_key, *table.required) if frame[c].isna().any()
        ]
        if nulls:
            raise ValueError(f"{table.name} has nulls in required fields {nulls}")
        repeated = int(frame.duplicated(subset=list(table.primary_key)).sum())
        if repeated:
            raise ValueError(f"{table.name} repeats its primary key in {repeated} rows")
        for column, allowed in table.enums.items():
            unknown = set(frame[column].dropna().unique()) - allowed
            if unknown:
                raise ValueError(
                    f"{table.name}.{column} has values outside TIDES: {sorted(unknown)}"
                )

    key = list(TRIP_KEY)
    orphans = tables.stop_visits[key].merge(
        tables.trips_performed[key].drop_duplicates(), how="left", indicator=True
    )
    n_orphans = int((orphans["_merge"] == "left_only").sum())
    if n_orphans:
        raise ValueError(f"{n_orphans} stop visits have no performed trip")
    return tables
