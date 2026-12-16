"""The one sample dataset every test runs on, and how to read and rebuild it.

``data/raw/`` is a small APC extract (real SamTrans rows, edited as
``README.md`` says) and the ECR timepoints list. ``data/tides/`` is the
converter's output for it: the TIDES tables the metric tests read, and the
shapes and stops the distance tests measure against. ``generate.py`` rebuilds
``data/tides/`` by running the converter against the recorded warehouse
traffic in ``converters/cassettes/``, so the two halves always agree.
"""

from __future__ import annotations

import datetime
import json
from pathlib import Path

import geopandas as gpd
import pandas as pd

from converters import apc_samtrans
from converters.timepoints import read_timepoints
from converters.validation import (
    STOP_VISITS,
    TRIPS_PERFORMED,
    TidesTables,
    validate_tables,
)

DATA = Path(__file__).parent / "data"
RAW_APC = DATA / "raw" / "apc.csv"
TIMEPOINTS = DATA / "raw" / "timepoints.csv"
TIDES = DATA / "tides"
CASSETTES = Path(__file__).parent / "converters" / "cassettes"
CASSETTE = "convert_apc.yaml"

PROJECT = "cal-itp-data-infra"
# El Camino Real, the route the sample is converted for
ROUTE = "400"
# a route no record in the sample is on
NO_SUCH_ROUTE = "999"
# the service date the sample is converted for. The sample also has trips on
# other service dates (4001001 on 2025-09-03, and 4007125 of 2025-09-01,
# whose records all fall after midnight, on 2025-09-02's clock), which the
# converter's date filter must leave out
SERVICE_DATE = datetime.date(2025, 9, 2)

DATETIME_COLUMNS = [
    "schedule_arrival_time",
    "schedule_departure_time",
    "actual_arrival_time",
    "actual_departure_time",
]


def read_raw() -> pd.DataFrame:
    return apc_samtrans.read_extract(RAW_APC)


def read_sample_timepoints() -> pd.DataFrame:
    return read_timepoints(str(TIMEPOINTS))


# ---- the converter run, shared by the converter tests and generate.py ----


def _sql_of(request) -> str | None:
    """The SQL a BigQuery request carries, if any.

    Query requests also carry a random ``requestId``, so matching on the whole
    body would never replay. Every other request (polling, paging) has no body
    and is matched on its path and query string alone.
    """
    if not request.body:
        return None
    body = request.body
    if isinstance(body, bytes):
        body = body.decode("utf-8")
    try:
        return json.loads(body).get("query")
    except (ValueError, AttributeError):
        return body


def bigquery_sql_matcher(r1, r2) -> None:
    assert _sql_of(r1) == _sql_of(r2), "different SQL"


def _bigquery_only(request):
    """Record a request only if it goes to BigQuery; vcr passes the rest through."""
    return request if request.host == "bigquery.googleapis.com" else None


VCR_CONFIG = {
    # cassettes are committed: keep credentials out of them
    "filter_headers": [
        "authorization",
        "x-goog-api-client",
        "x-goog-user-project",
        "user-agent",
    ],
    # only BigQuery is ever recorded. Token exchanges happen only while
    # recording and carry live tokens (glogin goes through sts.googleapis.com),
    # so an allow-list, not a list of auth hosts
    "before_record_request": _bigquery_only,
    "match_on": ["method", "scheme", "host", "path", "query", "bigquery_sql"],
    "decode_compressed_response": True,
}


def bigquery_client(recording: bool):
    """The BigQuery client ``convert_apc`` queries the warehouse through.

    A client needs credentials just to be made, and by default it looks for
    the caller's (``glogin``). On replay every response comes from the
    cassette, so anonymous credentials do: the tests run in CI and offline
    with no login. Recording sends the queries for real, so it uses the
    caller's own.
    """
    import google.auth
    from google.auth.credentials import AnonymousCredentials
    from google.cloud import bigquery

    if recording:
        credentials, _ = google.auth.default(
            scopes=["https://www.googleapis.com/auth/bigquery"]
        )
    else:
        credentials = AnonymousCredentials()
    return bigquery.Client(project=PROJECT, credentials=credentials)


# ---- the TIDES half ----


def _read_csv(path: Path) -> pd.DataFrame:
    """A CSV as ``to_csv`` wrote it: strings, with blanks as nulls."""
    frame = pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""])
    frame["service_date"] = pd.to_datetime(frame["service_date"]).dt.date
    for column in DATETIME_COLUMNS:
        if column in frame.columns:
            frame[column] = pd.to_datetime(frame[column])
    if "timepoint" in frame.columns:
        frame["timepoint"] = frame["timepoint"].map(
            {"True": True, "False": False}, na_action="ignore"
        )
    return frame


def read_tides() -> TidesTables:
    """The sample's TIDES tables, at TIDES dtypes (a fresh copy each call)."""
    return validate_tables(
        TidesTables(
            STOP_VISITS.conform(_read_csv(TIDES / "stop_visits.csv")),
            TRIPS_PERFORMED.conform(_read_csv(TIDES / "trips_performed.csv")),
        )
    )


def read_shapes() -> gpd.GeoDataFrame:
    return gpd.read_parquet(TIDES / "shapes.parquet")


def read_stops() -> gpd.GeoDataFrame:
    return gpd.read_parquet(TIDES / "stops.parquet")
