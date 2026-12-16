"""Write and read the TIDES tables as parquet, locally or on GCS."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from converters.validation import (
    STOP_VISITS,
    TRIPS_PERFORMED,
    TidesTables,
    validate_tables,
)
from utils.storage import open_file


def write_parquet(tables: TidesTables, directory: str) -> None:
    """Validate, then write ``stop_visits.parquet`` and ``trips_performed.parquet``.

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
    """Read the tables back at their dtypes. ``write_parquet`` validated them."""
    directory = directory.rstrip("/")
    with open_file(f"{directory}/stop_visits.parquet") as file:
        stop_visits = pd.read_parquet(file)
    with open_file(f"{directory}/trips_performed.parquet") as file:
        trips_performed = pd.read_parquet(file)
    return TidesTables(
        STOP_VISITS.conform(stop_visits), TRIPS_PERFORMED.conform(trips_performed)
    )
