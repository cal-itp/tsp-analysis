"""GTFS schedule lookups from the Cal-ITP warehouse, and attaching them to APC.

The APC extract knows its trips only by ``ext_trip_id``. Matching that to the
GTFS schedule ``trip_id`` on the same service date gives each trip its shape,
which is the ``pattern_id`` every metric groups by. Stop locations come from the
warehouse too, since TIDES stop visits carry no coordinates.

Tests marked ``vcr`` replay recorded BigQuery traffic from cassettes/ (see
conftest.py). Their inputs are pinned to a few real SamTrans trips and stops so
the recordings stay small, and they assert on structure and joins rather than
on counts that move as the warehouse is rebuilt.
"""

from __future__ import annotations

import datetime
from pathlib import Path

import geopandas as gpd
import pandas as pd
import pytest
import shapely

from converters import apc_samtrans
from converters.schema import (
    DATE_DTYPE,
    IN_SERVICE,
    STOP_VISITS,
    TRIPS_PERFORMED,
    TidesTables,
    validate_tables,
)
from converters.warehouse_gtfs import (
    CANCELED_VEHICLE_ID,
    SAMTRANS_SCHEDULE_FEED,
    TRIP_PATTERN_COLUMNS,
    TRIP_STOP_COLUMNS,
    attach_canceled_trips,
    attach_pattern_stops,
    attach_patterns,
    get_shapes,
    get_stops,
    get_trip_patterns,
    get_trip_stops,
)

APC_FIXTURES = Path(__file__).parent / "fixtures" / "apc"

SERVICE_DATES = [datetime.date(2025, 9, 2)]

# two El Camino Real trips the APC recorded on 9/2, by APC trip number (GTFS
# trip_short_name) and their GTFS trip_id; 4001100 is basic.csv's
ECR_TRIPS = {
    "4001100": "14120203-151-Blocks-Weekday-60",
    "4001094": "14120272-151-Blocks-Weekday-60",
}

# Palo Alto Transit Center bay 9 and El Camino Real & Middle Ave, with where
# the APC put the bus when it served them
APC_STOP_POSITIONS = {
    "347609": (37.44392, -122.166038),
    "346046": (37.451061, -122.178245),
}


def apc(*names: str) -> TidesTables:
    return apc_samtrans.convert([APC_FIXTURES / name for name in names])


def attach(tables: TidesTables, trip_patterns: pd.DataFrame) -> TidesTables:
    return attach_patterns(
        tables, trip_patterns, apc_samtrans.trip_numbers(tables.trips_performed)
    )


@pytest.fixture
def trip_patterns(bq_client):
    return get_trip_patterns(
        bq_client,
        feed_name=SAMTRANS_SCHEDULE_FEED,
        service_dates=SERVICE_DATES,
        trip_short_names=list(ECR_TRIPS),
    )


class TestGetTripPatterns:
    @pytest.mark.vcr
    def test_columns(self, trip_patterns):
        assert list(trip_patterns.columns) == TRIP_PATTERN_COLUMNS
        assert trip_patterns["service_date"].dtype == DATE_DTYPE
        for column in ("trip_short_name", "trip_id", "pattern_id", "route_id", "feed_key"):
            assert str(trip_patterns[column].dtype) == "string", column

    @pytest.mark.vcr
    def test_every_apc_trip_is_in_the_schedule(self, trip_patterns):
        # the premise of the whole join: ext_trip_id is the GTFS trip_short_name
        found = dict(zip(trip_patterns["trip_short_name"], trip_patterns["trip_id"]))
        assert found == ECR_TRIPS

    @pytest.mark.vcr
    def test_one_pattern_per_trip_and_date(self, trip_patterns):
        assert not trip_patterns.duplicated(["service_date", "trip_short_name"]).any()
        assert trip_patterns["pattern_id"].notna().all()


class TestGetTripPatternsWholeRoutes:
    """``whole_routes``: every trip on the routes the trip numbers are on, so
    the ones the source has no record of can be added as canceled."""

    @pytest.fixture
    def route_trips(self, bq_client):
        return get_trip_patterns(
            bq_client,
            feed_name=SAMTRANS_SCHEDULE_FEED,
            service_dates=SERVICE_DATES,
            trip_short_names=list(ECR_TRIPS),
            whole_routes=True,
        )

    @pytest.mark.vcr
    def test_the_whole_route_comes_back(self, route_trips, trip_patterns):
        found = dict(zip(route_trips["trip_short_name"], route_trips["trip_id"]))
        # the trips asked for, as the plain lookup finds them, and many more
        assert ECR_TRIPS.items() <= found.items()
        assert len(route_trips) > 10 * len(ECR_TRIPS)
        assert set(route_trips["route_id"]) == set(trip_patterns["route_id"])
        assert list(route_trips.columns) == TRIP_PATTERN_COLUMNS

    @pytest.mark.vcr
    def test_one_row_per_scheduled_trip(self, route_trips):
        assert not route_trips.duplicated(["service_date", "trip_id"]).any()
        assert route_trips["pattern_id"].notna().all()


class TestGetShapes:
    @pytest.mark.vcr
    def test_geometry(self, bq_client, trip_patterns):
        pattern_ids = trip_patterns["pattern_id"].unique().tolist()
        shapes = get_shapes(
            bq_client,
            feed_name=SAMTRANS_SCHEDULE_FEED,
            service_dates=SERVICE_DATES,
            pattern_ids=pattern_ids,
        )
        assert isinstance(shapes, gpd.GeoDataFrame)
        assert list(shapes.columns) == ["pattern_id", "feed_key", "geometry"]
        assert shapes.crs.to_epsg() == 4326
        assert sorted(shapes["pattern_id"]) == sorted(pattern_ids)
        assert (shapes.geom_type == "LineString").all()
        assert not shapes.geometry.is_empty.any()
        # El Camino Real runs down the Peninsula
        minx, miny, maxx, maxy = shapes.total_bounds
        assert -122.6 < minx < maxx < -122.0
        assert 37.3 < miny < maxy < 37.8


class TestGetStops:
    @pytest.fixture
    def stops(self, bq_client):
        return get_stops(
            bq_client,
            feed_name=SAMTRANS_SCHEDULE_FEED,
            service_dates=SERVICE_DATES,
            stop_ids=list(APC_STOP_POSITIONS),
        )

    @pytest.mark.vcr
    def test_columns(self, stops):
        assert isinstance(stops, gpd.GeoDataFrame)
        assert list(stops.columns) == [
            "stop_id",
            "stop_name",
            "stop_lat",
            "stop_lon",
            "feed_key",
            "geometry",
        ]
        assert stops.crs.to_epsg() == 4326
        assert not stops.duplicated("stop_id").any()

    @pytest.mark.vcr
    def test_coordinates_agree_with_geometry(self, stops):
        assert stops["stop_lat"].tolist() == pytest.approx(stops.geometry.y.tolist())
        assert stops["stop_lon"].tolist() == pytest.approx(stops.geometry.x.tolist())

    @pytest.mark.vcr
    def test_apc_stop_ids_are_gtfs_stop_ids(self, stops):
        assert sorted(stops["stop_id"]) == sorted(APC_STOP_POSITIONS)

        # each GTFS stop is within 100 m of where the APC saw the bus serve it
        apc_positions = gpd.GeoSeries.from_xy(
            [lon for _, lon in APC_STOP_POSITIONS.values()],
            [lat for lat, _ in APC_STOP_POSITIONS.values()],
            index=list(APC_STOP_POSITIONS),
            crs=4326,
        ).to_crs(3310)
        gtfs_positions = stops.set_index("stop_id").geometry.to_crs(3310)
        distance = apc_positions.distance(gtfs_positions.loc[apc_positions.index])
        assert (distance < 100).all(), distance.to_dict()


class TestAttachPatternsToRecordedTrips:
    @pytest.mark.vcr
    def test_basic_fixture_gets_its_trip_and_shape(self, trip_patterns):
        tables = attach(apc("basic.csv"), trip_patterns)
        validate_tables(tables)
        expected = trip_patterns.loc[
            trip_patterns["trip_short_name"] == "4001100", "pattern_id"
        ].item()
        assert (tables.stop_visits["pattern_id"] == expected).all()
        assert (tables.trips_performed["pattern_id"] == expected).all()
        assert tables.trips_performed["trip_id_scheduled"].tolist() == [ECR_TRIPS["4001100"]]
        assert tables.trips_performed["trip_id_performed"].tolist() == ["4001100"]


# the join itself is a pure function of frames, so it is pinned down here
# without the warehouse
def trip_pattern_rows(*rows) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "service_date": datetime.date.fromisoformat(date),
                "trip_short_name": number,
                "trip_id": f"gtfs-{number}-{date}",
                "pattern_id": pattern_id,
                "route_id": "400",
                "direction_id": 0,
                "feed_key": "f1",
            }
            for date, number, pattern_id in rows
        ],
        columns=TRIP_PATTERN_COLUMNS,
    ).astype(
        {
            "service_date": DATE_DTYPE,
            "trip_short_name": "string",
            "trip_id": "string",
            "pattern_id": "string",
            "route_id": "string",
            "direction_id": "Int64",
            "feed_key": "string",
        }
    )


def pattern_of(frame: pd.DataFrame, trip_id: str) -> list:
    return frame.loc[frame["trip_id_performed"] == trip_id, "pattern_id"].tolist()


def scheduled_of(trips: pd.DataFrame, trip_id: str) -> list:
    return trips.loc[trips["trip_id_performed"] == trip_id, "trip_id_scheduled"].tolist()


class TestAttachPatterns:
    @pytest.fixture
    def tables(self):
        return apc("non_revenue.csv", "overnight.csv", "multi_vehicle.csv")

    def test_matches_on_trip_number_and_service_date(self, tables):
        patterns = trip_pattern_rows(
            ("2025-09-02", "4001100", "shape-ecr"),
            # same trip id on another date must not leak across
            ("2025-09-03", "4001100", "shape-wrong-date"),
            # overnight trip: listed under 8/31 though it runs on 9/1's clock
            ("2025-08-31", "4007126", "shape-overnight"),
        )
        attached = attach(tables, patterns)
        validate_tables(attached)

        for frame in attached:
            assert set(pattern_of(frame, "4001100")) == {"shape-ecr"}
            assert set(pattern_of(frame, "4007126")) == {"shape-overnight"}
        trips = attached.trips_performed
        assert scheduled_of(trips, "4001100") == ["gtfs-4001100-2025-09-02"]
        assert scheduled_of(trips, "4007126") == ["gtfs-4007126-2025-08-31"]

    def test_every_vehicle_on_a_trip_gets_its_pattern(self, tables):
        attached = attach(
            tables, trip_pattern_rows(("2025-09-01", "1227042", "shape-122"))
        )
        for trip_id in ("1227042-854", "1227042-527"):
            # both buses ran the one scheduled trip
            assert scheduled_of(attached.trips_performed, trip_id) == [
                "gtfs-1227042-2025-09-01"
            ]
            assert pattern_of(attached.trips_performed, trip_id) == ["shape-122"]
            assert pattern_of(attached.stop_visits, trip_id) == ["shape-122"]

    def test_an_unmatched_trip_keeps_a_null_pattern(self, tables):
        attached = attach(
            tables, trip_pattern_rows(("2025-09-02", "4001100", "shape-ecr"))
        )
        for frame in attached:
            assert pd.isna(pattern_of(frame, "2927061")).all()
        assert pd.isna(scheduled_of(attached.trips_performed, "2927061")).all()

    def test_a_deadhead_trip_gets_no_pattern(self, tables):
        # the APC converter emits no deadhead trips, but TIDES has them: one
        # gets no pattern even if the schedule happens to list its number
        trips = tables.trips_performed
        deadhead = trips["trip_id_performed"] == "2927061"
        tables = tables._replace(
            trips_performed=trips.assign(
                trip_type=trips["trip_type"].mask(deadhead, "Deadhead"),
                schedule_relationship=trips["schedule_relationship"].mask(deadhead),
            )
        )
        attached = attach(
            tables, trip_pattern_rows(("2025-08-31", "2927061", "shape-x"))
        )
        assert pd.isna(pattern_of(attached.trips_performed, "2927061")).all()
        assert pd.isna(scheduled_of(attached.trips_performed, "2927061")).all()

    def test_changes_nothing_else(self, tables):
        attached = attach(
            tables, trip_pattern_rows(("2025-09-02", "4001100", "shape-ecr"))
        )
        filled = ["pattern_id", "trip_id_scheduled"]
        for before, after in zip(tables, attached):
            pd.testing.assert_frame_equal(
                after.drop(columns=filled, errors="ignore"),
                before.drop(columns=filled, errors="ignore"),
            )

    def test_ignores_a_repeated_number_the_source_does_not_have(self, tables):
        # with whole_routes the schedule brings the route's other trips too; a
        # repeated number among those is matched to nothing, so it is no error
        patterns = trip_pattern_rows(
            ("2025-09-02", "4001100", "shape-ecr"),
            ("2025-09-02", "9999999", "shape-a"),
            ("2025-09-02", "9999999", "shape-b"),
        )
        attached = attach(tables, patterns)
        assert set(pattern_of(attached.trips_performed, "4001100")) == {"shape-ecr"}

    def test_rejects_a_trip_number_with_two_scheduled_trips(self, tables):
        patterns = trip_pattern_rows(
            ("2025-09-02", "4001100", "shape-a"),
            ("2025-09-02", "4001100", "shape-b"),
        )
        with pytest.raises(ValueError, match="4001100"):
            attach(tables, patterns)


# ---------------------------------------------------------------------------
# stops the pattern serves, and the ones the bus passed
#
# The APC only records stops where the doors opened. Against the scheduled
# trip's GTFS stop_times, a pattern stop with no record between two served
# stops was passed: it becomes a stop visit with schedule_relationship
# "Skipped" and no times.


@pytest.fixture
def trip_stops(bq_client):
    return get_trip_stops(
        bq_client,
        feed_name=SAMTRANS_SCHEDULE_FEED,
        service_dates=SERVICE_DATES,
        trip_ids=list(ECR_TRIPS.values()),
    )


class TestGetTripStops:
    @pytest.mark.vcr
    def test_columns(self, trip_stops):
        assert list(trip_stops.columns) == TRIP_STOP_COLUMNS
        assert trip_stops["service_date"].dtype == DATE_DTYPE
        assert str(trip_stops["trip_id"].dtype) == "string"
        assert str(trip_stops["stop_id"].dtype) == "string"
        assert str(trip_stops["scheduled_stop_sequence"].dtype) == "Int64"
        assert str(trip_stops["scheduled_arrival_sec"].dtype) == "Int64"
        assert str(trip_stops["scheduled_departure_sec"].dtype) == "Int64"

    @pytest.mark.vcr
    def test_every_stop_has_its_schedule(self, trip_stops):
        # GTFS times every stop (interpolated where the agency does not), and a
        # bus never leaves before it arrives
        assert trip_stops["scheduled_arrival_sec"].notna().all()
        assert trip_stops["scheduled_departure_sec"].notna().all()
        assert (
            trip_stops["scheduled_departure_sec"] >= trip_stops["scheduled_arrival_sec"]
        ).all()

    @pytest.mark.vcr
    def test_every_trip_has_its_stops_in_order(self, trip_stops):
        assert sorted(trip_stops["trip_id"].unique()) == sorted(ECR_TRIPS.values())
        for _, stops in trip_stops.groupby(["service_date", "trip_id"]):
            assert stops["scheduled_stop_sequence"].is_unique
            assert len(stops) > 20  # El Camino Real has dozens of stops

    @pytest.mark.vcr
    def test_runs_palo_alto_to_daly_city(self, trip_stops):
        stops = trip_stops.loc[trip_stops["trip_id"] == ECR_TRIPS["4001100"]].sort_values(
            "scheduled_stop_sequence"
        )
        assert stops["stop_id"].iloc[0] == "347609"  # Palo Alto Transit Ctr bay 9
        assert stops["stop_id"].iloc[-1] == "332019"  # Daly City BART bay 3
        # basic.csv's three stops, in this order
        order = stops["stop_id"].tolist()
        assert order.index("347609") < order.index("346046") < order.index("346049")


class TestAttachPatternStopsToRecordedTrips:
    @pytest.mark.vcr
    def test_basic_fixture_against_its_pattern(self, trip_patterns, trip_stops):
        tables = attach_pattern_stops(
            attach(apc("basic.csv"), trip_patterns), trip_stops
        )
        validate_tables(tables)
        visits = tables.stop_visits.sort_values("trip_stop_sequence")

        served = visits.loc[visits["schedule_relationship"] == "Scheduled"]
        assert served["stop_id"].tolist() == ["347609", "346046", "346049"]
        assert served["scheduled_stop_sequence"].notna().all()
        # pattern order and performed order agree
        assert visits["scheduled_stop_sequence"].is_monotonic_increasing
        assert visits["trip_stop_sequence"].tolist() == list(range(1, len(visits) + 1))
        # every scheduled stop is visited, served or skipped, from the
        # pattern's first stop to its last
        scheduled = trip_stops.loc[trip_stops["trip_id"] == ECR_TRIPS["4001100"]]
        assert visits["scheduled_stop_sequence"].tolist() == sorted(
            scheduled["scheduled_stop_sequence"].tolist()
        )


# every APC fixture, converted together as the runbook does: about 20 timed
# stops over 10 service dates and several routes, including stops either side
# of midnight (overnight.csv's 23:58 and 24:04) and a trip split across the
# monthly files. Each fixture alone has only 0 to 3 timed stops
# full_trip.csv is left out: adding it would change this test's SQL, and its
# cassette with it, for one more timed stop or two
SCHEDULE_SAMPLE = sorted(
    path.name for path in APC_FIXTURES.glob("*.csv") if path.name != "full_trip.csv"
)


class TestGtfsScheduleAgreesWithApc:
    """Smoke check: where the APC published a scheduled time, GTFS agrees.

    The APC's ``sched_time`` is only meaningful at timed stops, and only to the
    minute. GTFS replaces it with a full arrival and departure at every stop. If
    the two disagree at the stops where both exist, GTFS is being read for the
    wrong feed version, the wrong trip, the wrong stop occurrence, or the wrong
    day across midnight, and none of its times can be trusted.
    """

    @pytest.mark.vcr
    def test_timed_stops_match_to_the_minute(self, bq_client):
        tables = apc(*SCHEDULE_SAMPLE)
        dates = tables.trips_performed["service_date"].unique()
        patterns = get_trip_patterns(
            bq_client,
            feed_name=SAMTRANS_SCHEDULE_FEED,
            service_dates=dates,
            trip_short_names=apc_samtrans.trip_numbers(tables.trips_performed).unique(),
        )
        tables = attach(tables, patterns)
        stops = get_trip_stops(
            bq_client,
            feed_name=SAMTRANS_SCHEDULE_FEED,
            service_dates=dates,
            trip_ids=tables.trips_performed["trip_id_scheduled"].dropna().unique(),
        )
        attached = attach_pattern_stops(tables, stops)

        key = ["service_date", "trip_id_performed", "stop_id", "actual_departure_time"]
        apc_timed = tables.stop_visits.loc[
            tables.stop_visits["schedule_arrival_time"].notna(),
            key + ["schedule_arrival_time"],
        ]
        compared = apc_timed.merge(
            attached.stop_visits[
                key + ["scheduled_stop_sequence", "schedule_arrival_time"]
            ],
            on=key,
            suffixes=("_apc", "_gtfs"),
            validate="one_to_one",
        )

        # every timed stop is compared, and each against GTFS, not its own copy
        assert len(compared) == len(apc_timed) >= 15
        assert compared["scheduled_stop_sequence"].notna().all(), compared.loc[
            compared["scheduled_stop_sequence"].isna(), key
        ]
        assert compared["service_date"].nunique() > 1
        off = compared.loc[
            compared["schedule_arrival_time_apc"].dt.floor("min")
            != compared["schedule_arrival_time_gtfs"].dt.floor("min")
        ]
        assert off.empty, f"GTFS disagrees with the APC schedule:\n{off.to_string()}"


SAMPLE_DATE = datetime.date(2025, 9, 2)


def make_tables(trips: dict, visits: list) -> TidesTables:
    """TIDES tables from a {trip: (pattern, trip_type)} map and visit tuples.

    A visit is (trip, stop, minute past 08:00) and is a served stop; its
    trip_stop_sequence is its order in time, as the APC converter numbers it.
    """
    stop_visits = pd.DataFrame(
        [
            {
                "service_date": SAMPLE_DATE,
                "trip_id_performed": trip_id,
                "pattern_id": trips[trip_id][0],
                "stop_id": stop_id,
                "actual_arrival_time": pd.Timestamp("2025-09-02 08:00")
                + pd.Timedelta(minutes=minute),
                "actual_departure_time": pd.Timestamp("2025-09-02 08:00")
                + pd.Timedelta(minutes=minute, seconds=20),
                "schedule_relationship": "Scheduled",
            }
            for trip_id, stop_id, minute in visits
        ],
        columns=list(STOP_VISITS.columns),
    )
    stop_visits["trip_stop_sequence"] = (
        stop_visits.groupby("trip_id_performed")["actual_arrival_time"]
        .rank(method="first")
        .astype(int)
    )
    trips_performed = pd.DataFrame(
        [
            {
                "service_date": SAMPLE_DATE,
                "trip_id_performed": trip_id,
                "vehicle_id": "v1",
                "trip_id_scheduled": trip_id,
                "pattern_id": pattern_id,
                "trip_type": trip_type,
                "schedule_relationship": "Scheduled" if pattern_id else None,
            }
            for trip_id, (pattern_id, trip_type) in trips.items()
        ],
        columns=list(TRIPS_PERFORMED.columns),
    )
    return TidesTables(
        STOP_VISITS.conform(stop_visits), TRIPS_PERFORMED.conform(trips_performed)
    )


def trip_stop_rows(stops_by_trip: dict, times: dict | None = None) -> pd.DataFrame:
    """GTFS stop_times for each scheduled trip: {trip: [stop, stop, ...]}.

    ``times`` gives (arrival_sec, departure_sec) by (trip, position); a stop
    time not given has none, so the visit keeps whatever scheduled time it had.
    """
    times = times or {}
    return pd.DataFrame(
        [
            {
                "service_date": SAMPLE_DATE,
                "trip_id": trip_id,
                "stop_id": stop_id,
                "scheduled_stop_sequence": position + 1,
                "scheduled_arrival_sec": times.get((trip_id, position), (None, None))[0],
                "scheduled_departure_sec": times.get((trip_id, position), (None, None))[1],
            }
            for trip_id, stops in stops_by_trip.items()
            for position, stop_id in enumerate(stops)
        ],
        columns=TRIP_STOP_COLUMNS,
    ).astype(
        {
            "service_date": DATE_DTYPE,
            "trip_id": "string",
            "stop_id": "string",
            "scheduled_stop_sequence": "Int64",
            "scheduled_arrival_sec": "Int64",
            "scheduled_departure_sec": "Int64",
        }
    )


def hms(clock: str) -> int:
    """GTFS seconds past midnight of an ``H:MM:SS`` clock, H past 23 allowed."""
    hours, minutes, seconds = (int(part) for part in clock.split(":"))
    return hours * 3600 + minutes * 60 + seconds


PATTERN = ["s1", "s2", "s3", "s4", "s5", "s6"]


def run(tables: TidesTables, trip_id: str) -> pd.DataFrame:
    """A performed trip's stop visits in trip_stop_sequence order."""
    visits = tables.stop_visits
    return visits.loc[visits["trip_id_performed"] == trip_id].sort_values(
        "trip_stop_sequence"
    )


class TestAttachPatternStops:
    def test_passed_stops_become_skipped_visits(self):
        tables = make_tables(
            {"t1": ("p1", "In service")},
            [("t1", "s1", 0), ("t1", "s2", 2), ("t1", "s4", 6), ("t1", "s6", 10)],
        )
        attached = attach_pattern_stops(tables, trip_stop_rows({"t1": PATTERN}))
        validate_tables(attached)
        t1 = run(attached, "t1")
        assert t1["stop_id"].tolist() == PATTERN
        assert t1["schedule_relationship"].tolist() == [
            "Scheduled", "Scheduled", "Skipped", "Scheduled", "Skipped", "Scheduled",
        ]
        assert t1["trip_stop_sequence"].tolist() == [1, 2, 3, 4, 5, 6]
        assert t1["scheduled_stop_sequence"].tolist() == [1, 2, 3, 4, 5, 6]

    def test_a_skipped_visit_has_no_actual_times_but_its_schedule(self):
        # the bus passed s2, so nothing was recorded there; GTFS still says
        # when it was due, which is what orders it among the other buses
        tables = make_tables(
            {"t1": ("p1", "In service")},
            [("t1", "s1", 0), ("t1", "s3", 4)],
        )
        times = {("t1", 1): (hms("8:02:00"), hms("8:02:30"))}
        t1 = run(attach_pattern_stops(tables, trip_stop_rows({"t1": PATTERN}, times)), "t1")
        skipped = t1.loc[t1["stop_id"] == "s2"].iloc[0]
        assert skipped["schedule_relationship"] == "Skipped"
        for column in ("actual_arrival_time", "actual_departure_time"):
            assert pd.isna(skipped[column]), column
        assert skipped["schedule_arrival_time"] == pd.Timestamp("2025-09-02 08:02:00")
        assert skipped["schedule_departure_time"] == pd.Timestamp("2025-09-02 08:02:30")
        assert skipped["pattern_id"] == "p1"
        assert skipped["service_date"] == SAMPLE_DATE

    def test_gtfs_times_replace_the_source_schedule(self):
        # the APC gave s3 a scheduled arrival of 08:05; GTFS says 08:04:00,
        # departing 08:04:30. GTFS is the schedule, so both come from it
        tables = make_tables(
            {"t1": ("p1", "In service")},
            [("t1", "s1", 0), ("t1", "s3", 4)],
        )
        visits = tables.stop_visits
        visits.loc[visits["stop_id"] == "s3", "schedule_arrival_time"] = pd.Timestamp(
            "2025-09-02 08:05"
        )
        times = {("t1", 2): (hms("8:04:00"), hms("8:04:30"))}
        t1 = run(attach_pattern_stops(tables, trip_stop_rows({"t1": PATTERN}, times)), "t1")
        s3 = t1.loc[t1["stop_id"] == "s3"].iloc[0]
        assert s3["schedule_arrival_time"] == pd.Timestamp("2025-09-02 08:04:00")
        assert s3["schedule_departure_time"] == pd.Timestamp("2025-09-02 08:04:30")

    def test_gtfs_hours_past_24_land_on_the_next_day(self):
        # a 9/2 trip published at 24:15 runs at 00:15 on 9/3 by the clock
        tables = make_tables(
            {"t1": ("p1", "In service")},
            [("t1", "s1", 0), ("t1", "s3", 4)],
        )
        times = {
            ("t1", 0): (hms("23:59:00"), hms("23:59:30")),
            ("t1", 1): (hms("24:07:00"), hms("24:07:00")),
            ("t1", 2): (hms("24:15:00"), hms("24:15:20")),
        }
        t1 = run(attach_pattern_stops(tables, trip_stop_rows({"t1": PATTERN}, times)), "t1")
        # s4 to s6, trailing skips, have no GTFS time in this fixture
        t1 = t1.head(3)
        assert t1["schedule_arrival_time"].tolist() == [
            pd.Timestamp("2025-09-02 23:59:00"),
            pd.Timestamp("2025-09-03 00:07:00"),
            pd.Timestamp("2025-09-03 00:15:00"),
        ]
        assert t1["schedule_departure_time"].iloc[-1] == pd.Timestamp("2025-09-03 00:15:20")
        # still 9/2's service
        assert (t1["service_date"] == SAMPLE_DATE).all()

    def test_a_stop_off_the_pattern_keeps_the_source_schedule(self):
        # x9 is not in stop_times, so GTFS has no time for it: the APC's
        # scheduled arrival stands, and there is no scheduled departure
        tables = make_tables(
            {"t1": ("p1", "In service")},
            [("t1", "s1", 0), ("t1", "x9", 1), ("t1", "s2", 2)],
        )
        visits = tables.stop_visits
        visits.loc[visits["stop_id"] == "x9", "schedule_arrival_time"] = pd.Timestamp(
            "2025-09-02 08:01"
        )
        times = {("t1", p): (hms(f"8:0{p}:00"), hms(f"8:0{p}:30")) for p in range(6)}
        t1 = run(attach_pattern_stops(tables, trip_stop_rows({"t1": PATTERN}, times)), "t1")
        x9 = t1.loc[t1["stop_id"] == "x9"].iloc[0]
        assert x9["schedule_arrival_time"] == pd.Timestamp("2025-09-02 08:01")
        assert pd.isna(x9["schedule_departure_time"])

    def test_served_visits_keep_their_times(self):
        tables = make_tables(
            {"t1": ("p1", "In service")},
            [("t1", "s1", 0), ("t1", "s3", 4)],
        )
        t1 = run(attach_pattern_stops(tables, trip_stop_rows({"t1": PATTERN})), "t1")
        s3 = t1.loc[t1["stop_id"] == "s3"].iloc[0]
        assert s3["actual_arrival_time"] == pd.Timestamp("2025-09-02 08:04")
        assert s3["trip_stop_sequence"] == 3
        assert s3["scheduled_stop_sequence"] == 3

    def test_stops_before_and_after_the_record_are_skipped(self):
        # the trip was first recorded at s2 and last at s4. SamTrans does not
        # run partial trips, so its APC was most likely off at s1 and after s4:
        # those stops are skipped, as the ones it passed in between are
        tables = make_tables(
            {"t1": ("p1", "In service")},
            [("t1", "s2", 0), ("t1", "s4", 4)],
        )
        t1 = run(attach_pattern_stops(tables, trip_stop_rows({"t1": PATTERN})), "t1")
        assert t1["stop_id"].tolist() == PATTERN
        assert t1["schedule_relationship"].tolist() == [
            "Skipped", "Scheduled", "Skipped", "Scheduled", "Skipped", "Skipped",
        ]
        assert t1["trip_stop_sequence"].tolist() == [1, 2, 3, 4, 5, 6]
        assert t1["scheduled_stop_sequence"].tolist() == [1, 2, 3, 4, 5, 6]
        assert t1.loc[t1["schedule_relationship"] == "Skipped", "actual_arrival_time"].isna().all()

    def test_a_trip_with_every_stop_served_is_unchanged_but_numbered(self):
        tables = make_tables(
            {"t1": ("p1", "In service")},
            [("t1", stop, i) for i, stop in enumerate(PATTERN)],
        )
        attached = attach_pattern_stops(tables, trip_stop_rows({"t1": PATTERN}))
        t1 = run(attached, "t1")
        assert t1["stop_id"].tolist() == PATTERN
        assert (t1["schedule_relationship"] == "Scheduled").all()
        # numbered: each visit gets its pattern position, and stays in order
        assert t1["scheduled_stop_sequence"].tolist() == [1, 2, 3, 4, 5, 6]
        assert t1["trip_stop_sequence"].tolist() == [1, 2, 3, 4, 5, 6]
        # unchanged: everything but the pattern position is as it came in
        pd.testing.assert_frame_equal(
            t1.drop(columns="scheduled_stop_sequence").reset_index(drop=True),
            run(tables, "t1").drop(columns="scheduled_stop_sequence").reset_index(drop=True),
        )

    def test_a_stop_off_the_pattern_is_kept_in_time_order(self):
        # x9 is not in the trip's stop_times (a detour, or a stop the APC
        # matched wrongly). It stays where the bus served it, with no pattern
        # position; the skipped s3 sits just before the next served pattern stop
        tables = make_tables(
            {"t1": ("p1", "In service")},
            [("t1", "s1", 0), ("t1", "s2", 2), ("t1", "x9", 3), ("t1", "s4", 6)],
        )
        t1 = run(attach_pattern_stops(tables, trip_stop_rows({"t1": PATTERN})), "t1")
        assert t1["stop_id"].tolist() == ["s1", "s2", "x9", "s3", "s4", "s5", "s6"]
        assert t1["schedule_relationship"].tolist() == [
            "Scheduled", "Scheduled", "Scheduled", "Skipped", "Scheduled", "Skipped", "Skipped",
        ]
        x9 = t1.loc[t1["stop_id"] == "x9"].iloc[0]
        assert pd.isna(x9["scheduled_stop_sequence"])

    def test_a_loop_matches_repeat_visits_in_order(self):
        # a loop serves s1 at the start and again at the end
        loop = ["s1", "s2", "s3", "s4", "s1"]
        tables = make_tables(
            {"t1": ("p1", "In service")},
            [("t1", "s1", 0), ("t1", "s2", 2), ("t1", "s4", 6), ("t1", "s1", 9)],
        )
        t1 = run(attach_pattern_stops(tables, trip_stop_rows({"t1": loop})), "t1")
        assert t1["stop_id"].tolist() == loop
        assert t1["scheduled_stop_sequence"].tolist() == [1, 2, 3, 4, 5]
        assert t1["schedule_relationship"].tolist()[2] == "Skipped"
        last = t1.iloc[-1]
        assert last["actual_arrival_time"] == pd.Timestamp("2025-09-02 08:09")

    def test_each_trip_uses_its_own_scheduled_stops(self):
        # two trips on one pattern can serve different stops (a short variant)
        tables = make_tables(
            {"t1": ("p1", "In service"), "t2": ("p1", "In service")},
            [("t1", "s1", 0), ("t1", "s4", 6), ("t2", "s1", 30), ("t2", "s4", 36)],
        )
        stops = trip_stop_rows({"t1": PATTERN, "t2": ["s1", "s3", "s4"]})
        attached = attach_pattern_stops(tables, stops)
        assert run(attached, "t1")["stop_id"].tolist() == PATTERN
        assert run(attached, "t2")["stop_id"].tolist() == ["s1", "s3", "s4"]

    def test_every_vehicle_on_a_trip_gets_skips_within_its_own_run(self):
        # a bus swap at s3: each performed trip covers part of the scheduled trip
        tables = make_tables(
            {"t1-a": ("p1", "In service"), "t1-b": ("p1", "In service")},
            [("t1-a", "s1", 0), ("t1-a", "s3", 4), ("t1-b", "s4", 6), ("t1-b", "s6", 10)],
        )
        tables = tables._replace(
            trips_performed=tables.trips_performed.assign(
                trip_id_scheduled=pd.array(["t1", "t1"], dtype="string")
            )
        )
        attached = attach_pattern_stops(tables, trip_stop_rows({"t1": PATTERN}))
        assert run(attached, "t1-a")["stop_id"].tolist() == ["s1", "s2", "s3"]
        assert run(attached, "t1-b")["stop_id"].tolist() == ["s4", "s5", "s6"]

    def test_a_trip_run_by_several_buses_is_extended_by_its_ends(self):
        # t1-a served s2 and s3, then t1-b took over at s5. The scheduled
        # trip's leading s1 goes to t1-a, its trailing s6 to t1-b. Nobody
        # knows which bus passed s4 at the handover, so it is not added
        tables = make_tables(
            {"t1-a": ("p1", "In service"), "t1-b": ("p1", "In service")},
            [("t1-a", "s2", 0), ("t1-a", "s3", 4), ("t1-b", "s5", 8)],
        )
        tables = tables._replace(
            trips_performed=tables.trips_performed.assign(
                trip_id_scheduled=pd.array(["t1", "t1"], dtype="string")
            )
        )
        attached = attach_pattern_stops(tables, trip_stop_rows({"t1": PATTERN}))
        validate_tables(attached)
        assert run(attached, "t1-a")["stop_id"].tolist() == ["s1", "s2", "s3"]
        assert run(attached, "t1-b")["stop_id"].tolist() == ["s5", "s6"]
        assert run(attached, "t1-b")["trip_stop_sequence"].tolist() == [1, 2]

    def test_trips_without_a_pattern_are_left_alone(self):
        tables = make_tables(
            {"t1": (None, "In service"), "dh": (None, "Deadhead")},
            [("t1", "s1", 0), ("t1", "s4", 6), ("dh", "s1", 20), ("dh", "s4", 26)],
        )
        attached = attach_pattern_stops(tables, trip_stop_rows({"t1": PATTERN, "dh": PATTERN}))
        pd.testing.assert_frame_equal(attached.stop_visits, tables.stop_visits)
        pd.testing.assert_frame_equal(attached.trips_performed, tables.trips_performed)

    def test_changes_nothing_else_on_served_visits(self):
        tables = make_tables(
            {"t1": ("p1", "In service")},
            [("t1", "s1", 0), ("t1", "s3", 4), ("t1", "s6", 10)],
        )
        attached = attach_pattern_stops(tables, trip_stop_rows({"t1": PATTERN}))
        served = attached.stop_visits.loc[
            attached.stop_visits["schedule_relationship"] == "Scheduled"
        ].sort_values("actual_arrival_time")
        renumbered = ["trip_stop_sequence", "scheduled_stop_sequence"]
        pd.testing.assert_frame_equal(
            served.drop(columns=renumbered).reset_index(drop=True),
            tables.stop_visits.sort_values("actual_arrival_time")
            .drop(columns=renumbered)
            .reset_index(drop=True),
        )
        pd.testing.assert_frame_equal(attached.trips_performed, tables.trips_performed)


# ---------------------------------------------------------------------------
# scheduled trips the source has no record of
#
# A trip the schedule has on a route and date the APC recorded, but the APC
# does not, is taken as not run: trips_performed "Canceled", and a "Missing"
# stop visit per scheduled stop.


class TestAttachCanceledTrips:
    @pytest.fixture
    def tables(self):
        # T1 and T3 ran, 08:00 to 08:40:20; T2 (08:15) between them did not
        return make_tables(
            {"T1": ("P", IN_SERVICE), "T3": ("P", IN_SERVICE)},
            [("T1", "s1", 0), ("T1", "s2", 5), ("T1", "s3", 10),
             ("T3", "s1", 30), ("T3", "s2", 35), ("T3", "s3", 40)],
        )

    @staticmethod
    def schedule(*trips):
        """Patterns and stop times for scheduled trips (number, first stop's
        H:MM:SS), each serving s1, s2, s3 five minutes apart."""
        patterns = trip_pattern_rows(*[("2025-09-02", number, "P") for number, _ in trips])
        stops, times = {}, {}
        for number, start in trips:
            trip_id = f"gtfs-{number}-2025-09-02"
            stops[trip_id] = ["s1", "s2", "s3"]
            for position in range(3):
                second = hms(start) + 300 * position
                times[(trip_id, position)] = (second, second + 30)
        return patterns, trip_stop_rows(stops, times)

    def add(self, tables, patterns, stops):
        return attach_canceled_trips(
            tables, patterns, stops, apc_samtrans.trip_numbers(tables.trips_performed)
        )

    def test_an_unrecorded_trip_is_canceled(self, tables):
        patterns, stops = self.schedule(("T1", "8:00:00"), ("T2", "8:15:00"), ("T3", "8:30:00"))
        added = self.add(tables, patterns, stops)
        validate_tables(added)

        trips = added.trips_performed.set_index("trip_id_performed")
        assert list(trips.index) == ["T1", "T3", "T2"]
        canceled = trips.loc["T2"]
        assert canceled["schedule_relationship"] == "Canceled"
        assert canceled["trip_type"] == IN_SERVICE
        assert canceled["vehicle_id"] == CANCELED_VEHICLE_ID
        assert canceled["trip_id_scheduled"] == "gtfs-T2-2025-09-02"
        assert canceled["pattern_id"] == "P"

    def test_its_stops_are_missing_visits_with_their_schedule(self, tables):
        patterns, stops = self.schedule(("T2", "8:15:00"))
        visits = run(self.add(tables, patterns, stops), "T2")

        assert visits["schedule_relationship"].tolist() == ["Missing"] * 3
        assert visits["trip_stop_sequence"].tolist() == [1, 2, 3]
        assert visits["scheduled_stop_sequence"].tolist() == [1, 2, 3]
        assert visits["stop_id"].tolist() == ["s1", "s2", "s3"]
        assert visits["pattern_id"].tolist() == ["P"] * 3
        assert visits["schedule_arrival_time"].tolist() == [
            pd.Timestamp("2025-09-02 08:15"),
            pd.Timestamp("2025-09-02 08:20"),
            pd.Timestamp("2025-09-02 08:25"),
        ]
        assert visits["schedule_departure_time"].iloc[0] == pd.Timestamp("2025-09-02 08:15:30")
        assert visits["actual_arrival_time"].isna().all()
        assert visits["actual_departure_time"].isna().all()

    def test_only_trips_inside_the_time_the_source_covers(self, tables):
        # 07:30 starts before the first APC record, 08:40 ends (08:50) after
        # the last: the extract cannot say whether either ran
        patterns, stops = self.schedule(("T0", "7:30:00"), ("T2", "8:15:00"), ("T4", "8:40:00"))
        trips = self.add(tables, patterns, stops).trips_performed

        assert set(trips["trip_id_performed"]) == {"T1", "T2", "T3"}

    def test_a_trip_with_no_number_or_no_stops_is_left_out(self, tables):
        patterns, stops = self.schedule(("T2", "8:15:00"))
        unnumbered = patterns.assign(trip_short_name=pd.NA, trip_id="gtfs-unnumbered")
        unnumbered_stops = stops.assign(trip_id="gtfs-unnumbered")
        no_stops = trip_pattern_rows(("2025-09-02", "T5", "P"))
        added = self.add(
            tables,
            pd.concat([unnumbered, no_stops], ignore_index=True),
            unnumbered_stops,
        )
        assert set(added.trips_performed["trip_id_performed"]) == {"T1", "T3"}

    def test_two_canceled_trips_sharing_a_number_stay_apart(self, tables):
        patterns, stops = self.schedule(("T2", "8:15:00"))
        twin = patterns.assign(trip_id="gtfs-T2-twin")
        twin_stops = stops.assign(trip_id="gtfs-T2-twin")
        added = self.add(
            tables,
            pd.concat([patterns, twin], ignore_index=True),
            pd.concat([stops, twin_stops], ignore_index=True),
        )
        validate_tables(added)
        assert set(added.trips_performed["trip_id_performed"]) == {
            "T1", "T3", "T2-gtfs-T2-2025-09-02", "T2-gtfs-T2-twin",
        }

    def test_the_recorded_trips_are_unchanged(self, tables):
        patterns, stops = self.schedule(("T1", "8:00:00"), ("T2", "8:15:00"), ("T3", "8:30:00"))
        added = self.add(tables, patterns, stops)
        for before, after in zip(tables, added):
            recorded = after.loc[after["trip_id_performed"].isin(["T1", "T3"])]
            pd.testing.assert_frame_equal(recorded.reset_index(drop=True), before)

    def test_nothing_to_add_leaves_the_tables_alone(self, tables):
        patterns, stops = self.schedule(("T1", "8:00:00"), ("T3", "8:30:00"))
        added = self.add(tables, patterns, stops)
        for before, after in zip(tables, added):
            pd.testing.assert_frame_equal(after, before)


# --- observed distance along the shape ---------------------------------------

# hand-drawn geometry is in California Albers metres, as attach_distances
# measures; the warehouse hands it over in WGS84
METRES = "EPSG:3310"

STRAIGHT = shapely.LineString([(0, 0), (1000, 0)])
STOP_XY = {"s1": (0, 0), "s2": (300, 0), "s3": (500, 0), "s4": (1000, 0)}


def distance_case(
    visits: list,
    *,
    lines: dict | None = None,
    stop_xy: dict | None = None,
    feeds: dict | None = None,
    patterns: dict | None = None,
):
    """attach_distances' inputs for a few hand-placed visits.

    A visit is ``(trip, stop, scheduled_stop_sequence, relationship)``, in trip
    order; served visits depart a minute apart. ``stop_xy`` places each stop,
    in metres (default ``STOP_XY``); a stop it leaves out has no location.
    ``lines`` maps (pattern, feed) to its line (default: pattern P on feed f1,
    ``STRAIGHT``), ``feeds`` a trip to its feed version (default f1), and
    ``patterns`` a trip to its pattern (default P; None for a trip the
    warehouse could not match).
    """
    lines = lines or {("P", "f1"): STRAIGHT}
    stop_xy = STOP_XY if stop_xy is None else stop_xy
    feeds = feeds or {}
    patterns = patterns or {}
    trip_ids = list(dict.fromkeys(visit[0] for visit in visits))
    pattern_of = {trip_id: patterns.get(trip_id, "P") for trip_id in trip_ids}

    start = pd.Timestamp("2025-09-02 08:00")
    rows = []
    for order, (trip_id, stop_id, sequence, relationship) in enumerate(visits):
        served = relationship == "Scheduled"
        departure = start + pd.Timedelta(minutes=order) if served else pd.NaT
        rows.append(
            {
                "service_date": SAMPLE_DATE,
                "trip_id_performed": trip_id,
                "pattern_id": pattern_of[trip_id],
                "stop_id": stop_id,
                "scheduled_stop_sequence": sequence,
                "actual_arrival_time": departure - pd.Timedelta(seconds=20)
                if served
                else pd.NaT,
                "actual_departure_time": departure,
                "schedule_relationship": relationship,
            }
        )
    stop_visits = pd.DataFrame(rows, columns=list(STOP_VISITS.columns))
    stop_visits["trip_stop_sequence"] = stop_visits.groupby("trip_id_performed").cumcount() + 1

    trips_performed = pd.DataFrame(
        [
            {
                "service_date": SAMPLE_DATE,
                "trip_id_performed": trip_id,
                "vehicle_id": "v1",
                "trip_id_scheduled": f"gtfs-{trip_id}" if pattern_of[trip_id] else None,
                "pattern_id": pattern_of[trip_id],
                "trip_type": IN_SERVICE,
                "schedule_relationship": "Scheduled",
            }
            for trip_id in trip_ids
        ],
        columns=list(TRIPS_PERFORMED.columns),
    )
    tables = TidesTables(
        STOP_VISITS.conform(stop_visits), TRIPS_PERFORMED.conform(trips_performed)
    )

    trip_patterns = pd.DataFrame(
        [
            {
                "service_date": SAMPLE_DATE,
                "trip_short_name": trip_id,
                "trip_id": f"gtfs-{trip_id}",
                "pattern_id": pattern_of[trip_id],
                "route_id": "400",
                "direction_id": 0,
                "feed_key": feeds.get(trip_id, "f1"),
            }
            for trip_id in trip_ids
            if pattern_of[trip_id]
        ],
        columns=TRIP_PATTERN_COLUMNS,
    ).astype(
        {
            "service_date": DATE_DTYPE,
            "trip_short_name": "string",
            "trip_id": "string",
            "pattern_id": "string",
            "route_id": "string",
            "direction_id": "Int64",
            "feed_key": "string",
        }
    )

    shapes = gpd.GeoDataFrame(
        {
            "pattern_id": pd.array([pattern for pattern, _ in lines], dtype="string"),
            "feed_key": pd.array([feed for _, feed in lines], dtype="string"),
        },
        geometry=list(lines.values()),
        crs=METRES,
    ).to_crs(4326)
    stop_points = gpd.GeoSeries(
        [shapely.Point(xy) for xy in stop_xy.values()], crs=METRES
    ).to_crs(4326)
    stops = gpd.GeoDataFrame(
        {
            "stop_id": pd.array(list(stop_xy), dtype="string"),
            "stop_name": list(stop_xy),
            "stop_lat": stop_points.y.to_numpy(),
            "stop_lon": stop_points.x.to_numpy(),
            "feed_key": pd.array(["f1"] * len(stop_xy), dtype="string"),
        },
        geometry=stop_points.to_numpy(),
        crs=4326,
    )
    return tables, trip_patterns, shapes, stops


def attach_distances(*args, **kwargs) -> TidesTables:
    """Imported when first run, so the rest of this file runs without it."""
    from converters.warehouse_gtfs import attach_distances

    return attach_distances(*args, **kwargs)


def distances(tables: TidesTables, trip_id: str) -> list:
    """A trip's ``distance`` in trip order, None where null."""
    values = run(tables, trip_id)["distance"]
    return [None if pd.isna(value) else int(value) for value in values]


def served(trip_id, stop_id, sequence):
    return (trip_id, stop_id, sequence, "Scheduled")


def skipped(trip_id, stop_id, sequence):
    return (trip_id, stop_id, sequence, "Skipped")


# every stop of STRAIGHT served
ALONG_THE_LINE = [
    served("t1", "s1", 1),
    served("t1", "s2", 2),
    served("t1", "s3", 3),
    served("t1", "s4", 4),
]


class TestAttachDistances:
    """TIDES ``stop_visits.distance``: the distance, in metres, from the
    previous stop the bus served, measured **along the pattern's shape**
    between the two stops' locations.

    Each served visit's stop is placed on the shape of the trip's pattern and
    feed version, forward-only in trip order (as ``utils.maps.line_segments``
    does), and the distance is the gap from the previous served stop's place.
    Straight lines between stops would cut every curve: on real ECR they come
    out 6-7% short of the shape even through every stop.

    The bus's own recorded position (``veh_lat``/``veh_long``) is not used. On
    Sep-Oct ECR it moves a timepoint segment's distance by a median 0.18% and
    its p50 and p20 speeds by under 1.1%; on 500 m stop-to-stop segments it
    adds a few percent of GPS scatter (the bus sits a median 6.5 m along the
    line from its pole) and flags no other speed over 60 mph. It is not worth
    the rules a noisy position needs.
    """

    def test_the_gap_along_the_line_from_the_previous_stop(self):
        result = attach_distances(*distance_case(ALONG_THE_LINE))
        validate_tables(result)
        assert distances(result, "t1") == [None, 300, 200, 500]

    def test_along_the_shape_not_in_a_straight_line(self):
        """The line goes 300 m east, 400 m north, 300 m east. s1 to s2, the
        line's two ends, are 721 m apart as the crow flies, 1000 m along it."""
        bend = shapely.LineString([(0, 0), (300, 0), (300, 400), (600, 400)])
        case = distance_case(
            [served("t1", "s1", 1), served("t1", "s2", 2)],
            lines={("P", "f1"): bend},
            stop_xy={"s1": (0, 0), "s2": (600, 400)},
        )
        assert distances(attach_distances(*case), "t1") == [None, 1000]

    def test_a_stop_beside_the_line_is_placed_where_it_is_nearest(self):
        """A stop pole 12 m off the line counts from its nearest point on it."""
        case = distance_case(
            [served("t1", "s1", 1), served("t1", "s2", 2)],
            stop_xy={"s1": (0, -12), "s2": (300, 12)},
        )
        assert distances(attach_distances(*case), "t1") == [None, 300]

    def test_the_first_served_stop_has_none(self):
        """There is no stop before it to measure from."""
        assert distances(attach_distances(*distance_case(ALONG_THE_LINE)), "t1")[0] is None

    def test_a_skipped_stop_has_none_and_the_next_measures_across_it(self):
        case = distance_case(
            [
                served("t1", "s1", 1),
                skipped("t1", "s2", 2),
                served("t1", "s3", 3),
                served("t1", "s4", 4),
            ]
        )
        assert distances(attach_distances(*case), "t1") == [None, None, 500, 500]

    def test_skips_before_the_first_record_change_nothing(self):
        case = distance_case(
            [
                skipped("t1", "s1", 1),
                served("t1", "s2", 2),
                served("t1", "s3", 3),
                skipped("t1", "s4", 4),
            ]
        )
        assert distances(attach_distances(*case), "t1") == [None, None, 200, None]

    def test_missing_visits_have_none(self):
        """A canceled trip: every visit Missing."""
        case = distance_case(
            [("t1", stop, sequence, "Missing")
             for sequence, stop in enumerate(STOP_XY, start=1)]
        )
        assert distances(attach_distances(*case), "t1") == [None] * 4

    def test_a_line_passing_a_stop_twice_does_not_double_back(self):
        """The line runs 1000 m east, 10 m north, and 900 m back west. s3, at
        x = 150 on the way back, is also 10 m from the way out, ahead of s1.

        Along the line from s2 (800 m) to s3: 200 m out, 10 m up, 850 m back.
        """
        loop = shapely.LineString([(0, 0), (1000, 0), (1000, 10), (100, 10)])
        case = distance_case(
            [served("t1", "s1", 1), served("t1", "s2", 2), served("t1", "s3", 3)],
            lines={("P", "f1"): loop},
            stop_xy={"s1": (0, 0), "s2": (800, 0), "s3": (150, 10)},
        )
        assert distances(attach_distances(*case), "t1") == [None, 800, 1060]

    def test_two_stops_at_one_place_are_zero_apart(self):
        """Two bays of one transit center, both at 300 m along the line."""
        case = distance_case(
            [served("t1", "s1", 1), served("t1", "s2", 2), served("t1", "s2b", 3)],
            stop_xy={**STOP_XY, "s2b": (300, 8)},
        )
        assert distances(attach_distances(*case), "t1") == [None, 300, 0]

    def test_a_stop_off_the_pattern_voids_both_gaps_it_ends(self):
        """The bus left its route to serve x, a stop not on the pattern. No
        distance along the shape describes that detour, nor the way back."""
        case = distance_case(
            [
                served("t1", "s1", 1),
                served("t1", "x", None),
                served("t1", "s3", 3),
                served("t1", "s4", 4),
            ],
            stop_xy={**STOP_XY, "x": (400, 60)},
        )
        assert distances(attach_distances(*case), "t1") == [None, None, None, 500]

    def test_a_stop_with_no_location_voids_both_gaps_it_ends(self):
        """The warehouse has no location for s2: s1 -> s2 and s2 -> s3 cannot
        be measured. s3 -> s4 can."""
        case = distance_case(
            ALONG_THE_LINE,
            stop_xy={stop: xy for stop, xy in STOP_XY.items() if stop != "s2"},
        )
        assert distances(attach_distances(*case), "t1") == [None, None, None, 500]

    def test_a_trip_with_no_pattern_has_none(self):
        case = distance_case(
            [served("t1", "s1", None), served("t1", "s2", None)],
            patterns={"t1": None},
        )
        assert distances(attach_distances(*case), "t1") == [None, None]

    def test_each_bus_on_a_trip_starts_afresh(self):
        """One scheduled trip run by two buses: each is its own performed trip,
        and neither measures from the other's last stop."""
        case = distance_case(
            [
                served("t1-a", "s1", 1),
                served("t1-a", "s2", 2),
                served("t1-b", "s3", 3),
                served("t1-b", "s4", 4),
            ]
        )
        result = attach_distances(*case)
        assert distances(result, "t1-a") == [None, 300]
        assert distances(result, "t1-b") == [None, 500]

    def test_each_trip_uses_its_own_feed_versions_shape(self):
        """Pattern P's shape changed between feed versions: on f2 it jogs 200 m
        north between 300 and 500 m. s2 -> s3 is 200 m on f1, 600 m on f2."""
        jog = shapely.LineString(
            [(0, 0), (300, 0), (300, 200), (500, 200), (500, 0), (1000, 0)]
        )
        case = distance_case(
            [
                *ALONG_THE_LINE,
                served("t2", "s1", 1),
                served("t2", "s2", 2),
                served("t2", "s3", 3),
                served("t2", "s4", 4),
            ],
            lines={("P", "f1"): STRAIGHT, ("P", "f2"): jog},
            feeds={"t2": "f2"},
        )
        result = attach_distances(*case)
        assert distances(result, "t1") == [None, 300, 200, 500]
        assert distances(result, "t2") == [None, 300, 600, 500]

    def test_is_whole_metres_at_the_tides_dtype(self):
        case = distance_case(
            [served("t1", "s1", 1), served("t1", "s2", 2)],
            stop_xy={"s1": (0, 0), "s2": (300.4, 0)},
        )
        result = attach_distances(*case)
        validate_tables(result)
        assert result.stop_visits["distance"].dtype == pd.Int64Dtype()
        assert distances(result, "t1") == [None, 300]

    def test_changes_nothing_else(self):
        case = distance_case(ALONG_THE_LINE)
        result = attach_distances(*case)
        pd.testing.assert_frame_equal(
            result.stop_visits.drop(columns="distance"), case[0].stop_visits
        )
        pd.testing.assert_frame_equal(result.trips_performed, case[0].trips_performed)


# full_trip.csv: every record of trip 4001004 on 9/2, bus 458, Palo Alto Transit
# Center (04:36) to Daly City BART (06:02) on pattern ECR1189, 44 km. It served
# the pattern's first and last stops, and 26 between
FULL_TRIP = "4001004"


class TestDistanceMatchesShapeLength:
    """A whole trip's distances add up to the warehouse shape it ran.

    The trip served both ends of its pattern, so the gaps between its served
    stops, measured along the shape, cover the shape from its first stop to its
    last: on ECR1189, the whole line (the stops sit at its ends). 0.1% is
    a tolerance only a wrong shape, wrong units, a doubled-back loop or a lost
    stretch breaks.
    """

    @pytest.mark.vcr
    def test_a_full_trip_sums_to_its_shape(self, bq_client):
        """One test, so the queries are recorded once."""
        tables = apc("full_trip.csv")
        lookup = dict(
            client=bq_client, feed_name=SAMTRANS_SCHEDULE_FEED, service_dates=SERVICE_DATES
        )
        patterns = get_trip_patterns(**lookup, trip_short_names=[FULL_TRIP])
        tables = attach(tables, patterns)
        trip_stops = get_trip_stops(
            **lookup, trip_ids=tables.trips_performed["trip_id_scheduled"].dropna().unique()
        )
        tables = attach_pattern_stops(tables, trip_stops)
        pattern_id = tables.trips_performed["pattern_id"].iloc[0]
        shapes = get_shapes(**lookup, pattern_ids=[pattern_id])
        stops = get_stops(**lookup, stop_ids=tables.stop_visits["stop_id"].unique())

        result = attach_distances(tables, patterns, shapes, stops)
        validate_tables(result)

        visits = run(result, FULL_TRIP)
        served_visits = visits.loc[visits["schedule_relationship"] == "Scheduled"]
        # the trip ran the whole pattern, and every gap after its first stop
        # is measured
        assert visits.iloc[0]["schedule_relationship"] == "Scheduled"
        assert visits.iloc[-1]["schedule_relationship"] == "Scheduled"
        assert served_visits["distance"].iloc[1:].notna().all()

        line = (
            shapes.loc[shapes["pattern_id"] == pattern_id].to_crs(METRES).geometry.iloc[0]
        )
        total = served_visits["distance"].sum()
        assert total == pytest.approx(line.length, rel=0.001), (total, line.length)
