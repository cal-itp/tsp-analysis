"""Rebuild ``data/tides/`` from ``data/raw/`` by running the converter.

Replays the converter tests' cassette, so it needs no credentials. After any
change to the raw sample or to a warehouse template, re-record the cassette
first (see ``tests_new/README.md``), then run:

    uv run python -m tests_new.data.generate
"""

from __future__ import annotations

import vcr

from converters.pipeline import convert_apc
from tests_new import sample


def main() -> None:
    recorder = vcr.VCR(cassette_library_dir=str(sample.CASSETTES), record_mode="none")
    recorder.register_matcher("bigquery_sql", sample.bigquery_sql_matcher)
    with recorder.use_cassette(sample.CASSETTE, **sample.VCR_CONFIG):
        converted = convert_apc(
            sample.read_raw(),
            sample.bigquery_client(recording=False),
            route=sample.ROUTE,
            service_dates=[sample.SERVICE_DATE],
            timepoints=sample.read_sample_timepoints(),
        )
    sample.TIDES.mkdir(exist_ok=True)
    tables = converted.tables
    tables.stop_visits.to_csv(sample.TIDES / "stop_visits.csv", index=False)
    tables.trips_performed.to_csv(sample.TIDES / "trips_performed.csv", index=False)
    converted.shapes.to_parquet(sample.TIDES / "shapes.parquet", index=False)
    converted.stops.to_parquet(sample.TIDES / "stops.parquet", index=False)
    print(
        f"wrote {len(tables.trips_performed)} trips and {len(tables.stop_visits)} "
        f"stop visits to {sample.TIDES}"
    )


if __name__ == "__main__":
    main()
