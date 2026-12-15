"""The TIDES tables every converter produces and every metric reads.

Two TIDES tables (https://tides-transit.org) are produced, each holding only the
columns this project uses:

- ``stop_visits``: one row per performed trip at a stop
- ``trips_performed``: one row per vehicle trip, with its scheduled trip, its
  vehicle and whether it was revenue service

Field types, required fields, primary keys and enumerations are read from the
spec files vendored in ``tides_spec/``, so there is one source of truth: naming a
column the spec does not have for a table fails at import.

Frames from other TIDES producers may carry more of the spec than this project
uses. That is fine: validation demands the project's columns, holds any other
spec field to its spec type, and refuses only columns TIDES does not define.

Datetimes are naive local (Pacific) clock times, as the sources deliver them.
``service_date`` is a true date (Arrow ``date32``), as TIDES types it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import pandas as pd
import pyarrow as pa

from utils.storage import open_file

SPEC_DIR = Path(__file__).parent / "tides_spec"

DATE_DTYPE = pd.ArrowDtype(pa.date32())

# TIDES (Frictionless table schema) field type -> the pandas dtype it is held at
SPEC_TYPE_TO_DTYPE = {
    "string": pd.StringDtype(),
    "integer": pd.Int64Dtype(),
    "number": "float64",
    "boolean": pd.BooleanDtype(),
    "datetime": "datetime64[ns]",
    "date": DATE_DTYPE,
}

IN_SERVICE = "In service"


@dataclass(frozen=True)
class TidesTable:
    """One TIDES table: the columns this project needs, within the full spec.

    ``columns`` are what the converters produce and the metrics depend on; a
    frame without any of them is invalid. Every other field the spec defines
    for the table (``optional_columns``) may also be present, from a richer
    source, and is checked against the spec but otherwise ignored.
    """

    name: str
    columns: tuple[str, ...]
    spec_columns: tuple[str, ...]
    dtypes: dict[str, object]
    """The pandas dtype of every spec field, not only ``columns``."""
    primary_key: tuple[str, ...]
    required: tuple[str, ...]
    enums: dict[str, frozenset]
    """Enumerated values of every spec field that has them."""

    @property
    def optional_columns(self) -> tuple[str, ...]:
        """Spec fields this project does not use."""
        return tuple(c for c in self.spec_columns if c not in self.columns)

    def empty(self) -> pd.DataFrame:
        """This table with no rows and only the project's columns."""
        return pd.DataFrame(
            {name: pd.Series(dtype=self.dtypes[name]) for name in self.columns}
        )

    def conform(self, frame: pd.DataFrame) -> pd.DataFrame:
        """The project's columns in order, then any other spec fields present.

        Every column is cast to its spec dtype. Columns outside the spec are
        dropped.

        Raises:
            ValueError: if any of the project's columns is missing.
        """
        missing = [column for column in self.columns if column not in frame.columns]
        if missing:
            raise ValueError(f"{self.name} is missing columns {missing}")
        extra = [c for c in self.optional_columns if c in frame.columns]
        selected = list(self.columns) + extra
        return (
            frame[selected]
            .astype({c: self.dtypes[c] for c in selected})
            .reset_index(drop=True)
        )


def load_table(name: str, columns: list[str]) -> TidesTable:
    """Read one table's spec and keep the given columns of it.

    Raises:
        ValueError: if a column is not in the spec for this table, or a field
            the spec requires is not among the columns.
    """
    spec = json.loads((SPEC_DIR / f"{name}.schema.json").read_text())
    fields = {field["name"]: field for field in spec["fields"]}

    unknown = [column for column in columns if column not in fields]
    if unknown:
        raise ValueError(f"TIDES {name} has no fields {unknown}")

    required = tuple(
        field_name
        for field_name, field in fields.items()
        if field.get("constraints", {}).get("required")
    )
    primary_key = spec.get("primaryKey", [])
    primary_key = tuple([primary_key] if isinstance(primary_key, str) else primary_key)
    missing = [column for column in (*required, *primary_key) if column not in columns]
    if missing:
        raise ValueError(f"TIDES {name} requires fields {missing}")

    return TidesTable(
        name=name,
        columns=tuple(columns),
        spec_columns=tuple(fields),
        dtypes={
            field_name: SPEC_TYPE_TO_DTYPE[field["type"]]
            for field_name, field in fields.items()
        },
        primary_key=primary_key,
        required=required,
        enums={
            field_name: frozenset(field["constraints"]["enum"])
            for field_name, field in fields.items()
            if "enum" in field.get("constraints", {})
        },
    )


STOP_VISITS = load_table(
    "stop_visits",
    [
        "service_date",
        "trip_id_performed",
        "trip_stop_sequence",
        "scheduled_stop_sequence",
        "pattern_id",
        "stop_id",
        "timepoint",
        "schedule_arrival_time",
        "schedule_departure_time",
        "actual_arrival_time",
        "actual_departure_time",
        "schedule_relationship",
    ],
)

TRIPS_PERFORMED = load_table(
    "trips_performed",
    [
        "service_date",
        "trip_id_performed",
        "vehicle_id",
        "trip_id_scheduled",
        "pattern_id",
        "trip_type",
        "schedule_relationship",
    ],
)

# a stop visit belongs to the performed trip with the same key
TRIP_KEY = ("service_date", "trip_id_performed")


class TidesTables(NamedTuple):
    """What a converter hands over: the stop visits and the trips they make up."""

    stop_visits: pd.DataFrame
    trips_performed: pd.DataFrame


def empty_tables() -> TidesTables:
    return TidesTables(STOP_VISITS.empty(), TRIPS_PERFORMED.empty())


def validate_table(frame: pd.DataFrame, table: TidesTable) -> pd.DataFrame:
    """Check a frame against its TIDES table, and hand it back.

    The frame needs every column in ``table.columns``, in any order. It may
    carry any other field the spec defines for the table too; those are held to
    their spec dtype and enumeration like the rest.

    Raises:
        ValueError: on a missing project column, a column the spec does not
            define for this table, a wrong dtype, a null in a required field, a
            repeated primary key, or a value outside a TIDES enumeration.
    """
    missing = [column for column in table.columns if column not in frame.columns]
    if missing:
        raise ValueError(f"{table.name} is missing columns {missing}")

    outside_spec = [c for c in frame.columns if c not in table.spec_columns]
    if outside_spec:
        raise ValueError(f"{table.name} has columns outside TIDES: {outside_spec}")

    wrong_dtypes = {
        column: str(frame[column].dtype)
        for column in frame.columns
        if frame[column].dtype != table.dtypes[column]
    }
    if wrong_dtypes:
        raise ValueError(f"{table.name} columns at the wrong dtype: {wrong_dtypes}")

    null_required = [
        column
        for column in (*table.required, *table.primary_key)
        if frame[column].isna().any()
    ]
    if null_required:
        raise ValueError(f"{table.name} has nulls in required fields {null_required}")

    repeated = frame.duplicated(subset=list(table.primary_key), keep=False)
    if repeated.any():
        raise ValueError(
            f"{table.name} has {int(repeated.sum())} rows that repeat its primary "
            f"key {list(table.primary_key)}"
        )

    for column, allowed in table.enums.items():
        if column not in frame.columns:
            continue
        unknown = set(frame[column].dropna().unique()) - allowed
        if unknown:
            raise ValueError(
                f"{table.name}.{column} has values outside TIDES: {sorted(unknown)}"
            )

    return frame


def validate_tables(tables: TidesTables) -> TidesTables:
    """Validate both tables, and that every stop visit has its performed trip.

    Raises:
        ValueError: as ``validate_table``, or for a stop visit whose
            (service_date, trip_id_performed) is not in trips_performed.
    """
    validate_table(tables.stop_visits, STOP_VISITS)
    validate_table(tables.trips_performed, TRIPS_PERFORMED)

    key = list(TRIP_KEY)
    orphans = tables.stop_visits[key].merge(
        tables.trips_performed[key].drop_duplicates(), how="left", indicator=True
    )
    n_orphans = int((orphans["_merge"] == "left_only").sum())
    if n_orphans:
        raise ValueError(f"{n_orphans} stop visits have no performed trip")

    return tables


def write_parquet(tables: TidesTables, directory: str) -> None:
    """Write ``stop_visits.parquet`` and ``trips_performed.parquet``.

    ``directory`` can be local or anything fsspec opens, such as ``gs://``
    (see :func:`utils.storage.open_file`).
    """
    validate_tables(tables)
    directory = directory.rstrip("/")
    if "://" not in directory:
        Path(directory).mkdir(parents=True, exist_ok=True)
    with open_file(f"{directory}/stop_visits.parquet", "wb") as file:
        tables.stop_visits.to_parquet(file, index=False)
    with open_file(f"{directory}/trips_performed.parquet", "wb") as file:
        tables.trips_performed.to_parquet(file, index=False)


def read_parquet(directory: str) -> TidesTables:
    """Read ``stop_visits.parquet`` and ``trips_performed.parquet``, at TIDES dtypes.

    Files from another TIDES producer may carry more spec fields than ours.
    Those are kept, after the project's columns.
    """
    directory = directory.rstrip("/")
    with open_file(f"{directory}/stop_visits.parquet") as file:
        stop_visits = pd.read_parquet(file)
    with open_file(f"{directory}/trips_performed.parquet") as file:
        trips_performed = pd.read_parquet(file)
    tables = TidesTables(
        STOP_VISITS.conform(stop_visits), TRIPS_PERFORMED.conform(trips_performed)
    )
    return validate_tables(tables)
