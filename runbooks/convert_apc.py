"""Convert a SamTrans APC extract to TIDES, with GTFS patterns from the warehouse.

Reads every APC CSV given (local or gs://) in one pass, since the monthly files
are cut at clock midnight and trips continue across them. Then it:

1. keeps one route's records (by ``current_route_id``), if ``--route`` is given,
   and only the service dates in ``--dates``, if given. Both apply before any
   warehouse query, so the queries cover only the trips kept
2. looks up each trip's pattern and scheduled stops in the Cal-ITP warehouse,
   adding skipped visits for stops the bus passed, and adds every other trip
   scheduled on the same routes and dates, within the time the extract covers,
   as canceled (TIDES trips_performed "Canceled", stop visits "Missing"): a
   trip with no APC record is taken as not run
3. marks timepoints, if ``--timepoints`` is given
4. fills each served visit's ``distance``: metres along the pattern's shape
   from the previous stop served, between the stops' warehouse locations
5. writes ``stop_visits.parquet`` and ``trips_performed.parquet`` (TIDES), plus
   ``shapes.parquet`` and ``stops.parquet`` (GeoParquet) for maps and
   ``dropped_trips.csv`` (the trips left out as APC artifacts: a bus's records
   under a trip number with none on a route at a stop), to ``--output``, and
   prints a summary

Needs Google credentials for the warehouse and GCS: run ``glogin`` first. The
APC extract and the ECR timepoints file are in GCS (a local copy works too):

    APC="gs://calitp-analytics-data/data-analyses/tsp-analysis/SamTrans APC September October 2025 w Data Dict/SamTrans APC September October 2025 Separate"
    uv run python runbooks/convert_apc.py \\
        --apc "$APC/*_APC.csv" \\
        --route 400 \\
        --dates 2025-09-02 2025-09-08..2025-09-12 \\
        --timepoints "$APC/ecr_timepoints.csv" \\
        --output output/ecr

``runbooks/timepoints/ecr_timepoints.csv`` is the same file, from
``ecr_timepoints.sql``.
"""

from __future__ import annotations

import argparse
import datetime
import glob
import sys

import fsspec
import pandas as pd
from google.cloud import bigquery

from converters import apc_samtrans, warehouse_gtfs
from converters.schema import IN_SERVICE, write_parquet
from converters.timepoints import attach_timepoints, read_timepoints
from utils.storage import open_file

PROJECT = "cal-itp-data-infra"


def expand(patterns: list[str]) -> list[str]:
    """Expand local and gs:// globs, keeping their order and dropping repeats."""
    paths: list[str] = []
    for pattern in patterns:
        if "://" in pattern:
            fs, _, _ = fsspec.get_fs_token_paths(pattern)
            protocol = pattern.split("://", 1)[0]
            matches = [f"{protocol}://{p}" for p in sorted(fs.glob(pattern))]
        else:
            matches = sorted(glob.glob(pattern))
        if not matches:
            raise SystemExit(f"no files match {pattern}")
        paths += [p for p in matches if p not in paths]
    return paths


def parse_dates(values: list[str]) -> list[datetime.date]:
    """Dates given as ``YYYY-MM-DD`` or inclusive ``YYYY-MM-DD..YYYY-MM-DD`` ranges."""
    dates: set[datetime.date] = set()
    for value in values:
        start, sep, end = value.partition("..")
        try:
            first = datetime.date.fromisoformat(start)
            last = datetime.date.fromisoformat(end) if sep else first
        except ValueError:
            raise SystemExit(f"bad date {value!r}: use YYYY-MM-DD or YYYY-MM-DD..YYYY-MM-DD")
        if last < first:
            raise SystemExit(f"bad date range {value!r}: end is before start")
        dates.update(first + datetime.timedelta(days=n) for n in range((last - first).days + 1))
    return sorted(dates)


def report_dropped(dropped: pd.DataFrame, limit: int = 20) -> None:
    """Print the trips the converter dropped as APC artifacts."""
    if dropped.empty:
        print("trips dropped as APC artifacts: none")
        return
    print(f"trips dropped as APC artifacts (a bus's records under a trip number with "
          f"none on a route at a stop): {len(dropped):,}, {dropped['records'].sum():,} records, "
          f"{dropped['ons'].sum():,.0f} ons / {dropped['offs'].sum():,.0f} offs")
    by_reason = dropped.groupby("reason").agg(trips=("records", "size"), records=("records", "sum"))
    print(by_reason.to_string())
    columns = ["service_date", "trip_number", "vehicle_id", "records", "first_record",
               "last_record", "routes", "ons", "offs", "reason"]
    shown = dropped.sort_values(["service_date", "trip_number", "vehicle_id"])[columns]
    print(shown.head(limit).to_string(index=False))
    if len(dropped) > limit:
        print(f"... and {len(dropped) - limit:,} more, in dropped_trips.csv")


def summarise(tables, shapes, stops) -> None:
    trips = tables.trips_performed
    visits = tables.stop_visits
    canceled = trips["schedule_relationship"] == warehouse_gtfs.CANCELED
    in_service = (trips["trip_type"] == IN_SERVICE) & ~canceled
    matched = trips.loc[in_service, "pattern_id"].notna()
    print(f"service dates: {trips['service_date'].min()} to {trips['service_date'].max()}")
    print(f"performed trips: {len(trips):,} ({in_service.sum():,} in service, "
          f"{(~in_service & ~canceled).sum():,} deadhead)")
    print(f"in-service trips matched to a GTFS pattern: {matched.mean():.1%} ({matched.sum():,} of {len(matched):,})")
    added = (trips["schedule_relationship"] == warehouse_gtfs.ADDED).sum()
    print(f"in-service trips not in the schedule, marked added: {added:,}")
    scheduled = matched.sum() + canceled.sum()
    print(f"scheduled trips with no APC record, added as canceled: {canceled.sum():,} "
          f"of {scheduled:,} ({canceled.sum() / scheduled if scheduled else 0:.1%})")
    print(f"stop visits: {len(visits):,}")
    print(visits["schedule_relationship"].value_counts().to_string())
    # a served stop on a matched trip that its GTFS stop_times does not list:
    # kept, with its times, but with no pattern position
    served_on_pattern = (visits["schedule_relationship"] == "Scheduled") & visits["pattern_id"].notna()
    off_pattern = served_on_pattern & visits["scheduled_stop_sequence"].isna()
    n_off, n_served = int(off_pattern.sum()), int(served_on_pattern.sum())
    share = n_off / n_served if n_served else 0.0
    print(f"served visits on matched trips not in the trip's GTFS stop_times: "
          f"{n_off:,} of {n_served:,} ({share:.2%})")
    if n_off:
        top = visits.loc[off_pattern, "stop_id"].value_counts().head(5)
        print("  most often at stops: " + ", ".join(f"{s} ({n:,})" for s, n in top.items()))
    flags = visits["timepoint"]
    if flags.notna().any():
        tp = visits.loc[flags.fillna(False)]
        print(f"timepoint visits: {len(tp):,}, of which skipped: {(tp['schedule_relationship'] == 'Skipped').mean():.1%}")
        print(f"visits on patterns the timepoints file does not cover: {flags.isna().sum():,}")
    served = visits["schedule_relationship"] == "Scheduled"
    if "distance" in visits.columns and served.any():
        measured = visits.loc[served, "distance"].notna()
        print(f"served visits with a distance from the previous stop: {measured.sum():,} "
              f"of {served.sum():,} ({measured.mean():.1%}; a trip's first, and either "
              f"side of a stop off the pattern, have none)")
    print(f"patterns with geometry: {len(shapes):,}; stops with a location: {len(stops):,} "
          f"of {visits['stop_id'].nunique():,} visited")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--apc", nargs="+", required=True, help="APC CSV paths or globs, local or gs://")
    parser.add_argument("--output", required=True, help="output directory, local or gs://")
    parser.add_argument("--route", help="keep only this APC route, e.g. 400 for ECR")
    parser.add_argument(
        "--dates",
        nargs="+",
        metavar="DATE",
        help="keep only these service dates: YYYY-MM-DD or inclusive YYYY-MM-DD..YYYY-MM-DD",
    )
    parser.add_argument("--timepoints", help="timepoints CSV (pattern_id, stop_id)")
    parser.add_argument("--gtfs-feed", default=warehouse_gtfs.SAMTRANS_SCHEDULE_FEED)
    parser.add_argument("--project", default=PROJECT, help="GCP project to bill queries to")
    args = parser.parse_args(argv)

    dates = parse_dates(args.dates) if args.dates else None
    paths = expand(args.apc)
    print(f"reading {len(paths)} APC file(s): {', '.join(paths)}")
    # the route is kept record by record (current_route_id), before trips are built
    tables, dropped = apc_samtrans.convert_with_report(
        apc_samtrans.read_extract(paths), route=args.route
    )
    if args.route:
        print(f"kept route {args.route}: {len(tables.trips_performed):,} performed trips")
    if dates:
        # every file is still read, since a trip can continue into the next file
        tables = apc_samtrans.filter_dates(tables, dates)
        dropped = dropped.loc[dropped["service_date"].isin(dates)]
        found = set(tables.trips_performed["service_date"])
        print(f"kept {len(found)} of {len(dates)} requested service date(s): "
              f"{len(tables.trips_performed):,} performed trips")
        if missing := [str(d) for d in dates if d not in found]:
            print(f"warning: no trips on {', '.join(missing)}")
    if tables.trips_performed.empty:
        sys.exit("no trips to convert")

    trips = tables.trips_performed
    service_dates = trips["service_date"].unique()
    trip_numbers = apc_samtrans.trip_numbers(trips)
    in_service = trip_numbers[trips["trip_type"] == IN_SERVICE].unique()
    client = bigquery.Client(project=args.project)
    lookup = dict(client=client, feed_name=args.gtfs_feed, service_dates=service_dates)

    print("querying the warehouse for patterns and scheduled stops")
    # every trip on the APC trips' routes, so the ones it has no record of can
    # be added as canceled
    trip_patterns = warehouse_gtfs.get_trip_patterns(
        **lookup, trip_short_names=in_service, whole_routes=True
    )
    tables = warehouse_gtfs.attach_patterns(tables, trip_patterns, trip_numbers)
    # stops for every scheduled trip on the routes: the recorded ones and the
    # canceled ones alike, in the one query
    trip_stops = warehouse_gtfs.get_trip_stops(
        **lookup, trip_ids=trip_patterns["trip_id"].dropna().unique()
    )
    tables = warehouse_gtfs.attach_pattern_stops(tables, trip_stops)
    tables = warehouse_gtfs.attach_canceled_trips(tables, trip_patterns, trip_stops, trip_numbers)
    if args.timepoints:
        tables = attach_timepoints(tables, read_timepoints(args.timepoints))

    pattern_ids = tables.trips_performed["pattern_id"].dropna().unique()
    shapes = warehouse_gtfs.get_shapes(**lookup, pattern_ids=pattern_ids)
    stops = warehouse_gtfs.get_stops(**lookup, stop_ids=tables.stop_visits["stop_id"].unique())
    # distance along the shape from each served stop to the previous one
    tables = warehouse_gtfs.attach_distances(tables, trip_patterns, shapes, stops)

    output = args.output.rstrip("/")
    write_parquet(tables, output)
    with open_file(f"{output}/shapes.parquet", "wb") as file:
        shapes.to_parquet(file, index=False)
    with open_file(f"{output}/stops.parquet", "wb") as file:
        stops.to_parquet(file, index=False)
    dropped.to_csv(f"{output}/dropped_trips.csv", index=False)
    print(f"wrote {output}/{{stop_visits,trips_performed,shapes,stops}}.parquet "
          f"and dropped_trips.csv\n")
    summarise(tables, shapes, stops)
    report_dropped(dropped)


if __name__ == "__main__":
    main()
