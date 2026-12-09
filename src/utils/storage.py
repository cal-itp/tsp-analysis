"""Opening local or ``gs://`` files for pandas and geopandas parquet I/O."""

from __future__ import annotations

import fsspec


def open_file(path: str, mode: str = "rb"):
    """``fsspec.open``: a local file, or a ``gs://`` one through ``gcsfs``.

    Pass the opened file to ``to_parquet``/``read_parquet`` rather than the
    path. Given a bare ``gs://`` path, pandas and geopandas hand parquet I/O to
    pyarrow's native GCS client, which cannot use the
    ``external_account_authorized_user`` credentials ``glogin`` writes
    ("Unsupported credential type"). ``gcsfs`` authenticates through
    ``google-auth``, which can, and is what ``calitp_data_analysis.get_fs``
    uses too. CSV I/O already goes through fsspec and needs none of this.
    """
    return fsspec.open(path, mode)
