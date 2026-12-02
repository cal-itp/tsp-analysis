"""Record-and-replay for the warehouse converter, with pytest-vcr.

The warehouse converter talks to BigQuery over its REST API. The first run of a
test marked ``@pytest.mark.vcr`` makes the real calls and writes them to
``cassettes/<test>.yaml``. Later runs replay that file and touch no network.
Nothing is mocked: the converter's own client issues its own requests, and only
the transport underneath is replaced.

To record, sign in (``glogin``) and run with ``--vcr-record=once`` after deleting
the cassette to refresh. See README.md.
"""

from __future__ import annotations

import json
from pathlib import Path

import google.auth
import pytest
from google.auth.credentials import AnonymousCredentials
from google.cloud import bigquery

PROJECT = "cal-itp-data-infra"

# record modes that reach the network even when a cassette already exists
RECORDING_MODES = {"all", "new_episodes"}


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


BIGQUERY_HOST = "bigquery.googleapis.com"


def _bigquery_only(request):
    """Record a request only if it goes to BigQuery; vcr passes the rest through."""
    return request if request.host == BIGQUERY_HOST else None


def bigquery_sql_matcher(r1, r2) -> None:
    assert _sql_of(r1) == _sql_of(r2), "different SQL"


@pytest.fixture(scope="module")
def vcr_config():
    return {
        # cassettes are committed: keep credentials out of them
        "filter_headers": [
            "authorization",
            "x-goog-api-client",
            "x-goog-user-project",
            "user-agent",
        ],
        # only BigQuery is ever recorded. Token exchanges happen only while
        # recording and carry live tokens: glogin's workforce identity login goes
        # through sts.googleapis.com, so an allow-list, not a list of auth hosts
        "before_record_request": _bigquery_only,
        "match_on": ["method", "scheme", "host", "path", "query", "bigquery_sql"],
        "decode_compressed_response": True,
    }


@pytest.fixture(scope="module")
def vcr(vcr):
    vcr.register_matcher("bigquery_sql", bigquery_sql_matcher)
    return vcr


@pytest.fixture
def bq_client(request, vcr_cassette_dir, vcr_cassette_name) -> bigquery.Client:
    """A BigQuery client: anonymous on replay, the caller's own when recording.

    Replaying needs no credentials at all, so the tests run offline and in CI.
    """
    cassette = Path(vcr_cassette_dir) / f"{vcr_cassette_name}.yaml"
    record_mode = request.config.getoption("--vcr-record") or "once"
    if cassette.exists() and record_mode not in RECORDING_MODES:
        credentials = AnonymousCredentials()
    else:
        credentials, _ = google.auth.default(
            scopes=["https://www.googleapis.com/auth/bigquery"]
        )
    return bigquery.Client(project=PROJECT, credentials=credentials)
