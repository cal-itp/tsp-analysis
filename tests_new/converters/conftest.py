"""The converter, run once per test module on the sample extract.

The warehouse queries replay from ``cassettes/convert_apc.yaml`` (pytest-vcr),
so the tests need no credentials. Every module replays the same cassette: it
holds one full run of ``converters.pipeline.convert_apc`` on the sample.

To re-record (after a change to the sample or to a warehouse template, since
the matcher includes the SQL): ``glogin``, delete the cassette, then
``uv run --group test pytest tests_new/converters --vcr-record=once``.
"""

from __future__ import annotations

import pandas as pd
import pytest

from converters.pipeline import ConvertedApc, convert_apc
from tests_new import sample

# record modes that reach the network even when a cassette already exists
RECORDING_MODES = {"all", "new_episodes"}


@pytest.fixture(scope="module")
def vcr_config():
    return sample.VCR_CONFIG


@pytest.fixture(scope="module")
def vcr_cassette_dir():
    return str(sample.CASSETTES)


@pytest.fixture(scope="module")
def vcr(vcr):
    vcr.register_matcher("bigquery_sql", sample.bigquery_sql_matcher)
    return vcr


@pytest.fixture(scope="module")
def raw() -> pd.DataFrame:
    """The sample extract, as the converter reads it."""
    return sample.read_raw()


@pytest.fixture(scope="module")
def raw_on_route(raw) -> pd.DataFrame:
    """The sample's records on the route and service date converted, parsed.

    A record's service date is its ``transit_date_time``, not its clock date:
    4007125's records are all after midnight on 2025-09-02, but its service
    date is 2025-09-01.
    """
    records = raw.loc[raw["current_route_id"] == sample.ROUTE].copy()
    for column in ["open_date_time", "close_date_time", "transit_date_time"]:
        records[column] = pd.to_datetime(records[column])
    records["service_date"] = records["transit_date_time"].dt.date
    return records.loc[records["service_date"] == sample.SERVICE_DATE]


@pytest.fixture(scope="module")
def timepoints() -> pd.DataFrame:
    return sample.read_sample_timepoints()


@pytest.fixture(scope="module")
def converted(request, vcr, raw, timepoints) -> ConvertedApc:
    """The whole conversion of the sample, for route 400 on 2025-09-02."""
    cassette = sample.CASSETTES / sample.CASSETTE
    record_mode = request.config.getoption("--vcr-record") or "once"
    recording = not cassette.exists() or record_mode in RECORDING_MODES
    with vcr.use_cassette(sample.CASSETTE):
        return convert_apc(
            raw,
            sample.bigquery_client(recording=recording),
            route=sample.ROUTE,
            service_dates=[sample.SERVICE_DATE],
            timepoints=timepoints,
        )


@pytest.fixture(scope="module")
def converted_no_route(raw, timepoints) -> ConvertedApc:
    """The conversion for a route the sample has no record on.

    With no trips it never reaches the warehouse, so it needs no cassette.
    """
    return convert_apc(
        raw,
        sample.bigquery_client(recording=False),
        route=sample.NO_SUCH_ROUTE,
        timepoints=timepoints,
    )
