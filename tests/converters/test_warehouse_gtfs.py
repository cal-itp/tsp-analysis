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

from converters import apc_samtrans
from converters.schema import (
    DATE_DTYPE,
    STOP_VISITS,
    TRIPS_PERFORMED,
    TidesTables,
    validate_tables,
)
from converters.warehouse_gtfs import (
    SAMTRANS_SCHEDULE_FEED,
    TRIP_PATTERN_COLUMNS,
    TRIP_STOP_COLUMNS,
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
        # any skipped stop lies between the first and last served stop
        skipped = visits.loc[visits["schedule_relationship"] == "Skipped"]
        assert skipped["trip_stop_sequence"].between(
            served["trip_stop_sequence"].min(), served["trip_stop_sequence"].max()
        ).all()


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


def trip_stop_rows(stops_by_trip: dict) -> pd.DataFrame:
    """GTFS stop_times for each scheduled trip: {trip: [stop, stop, ...]}."""
    return pd.DataFrame(
        [
            {
                "service_date": SAMPLE_DATE,
                "trip_id": trip_id,
                "stop_id": stop_id,
                "scheduled_stop_sequence": position + 1,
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
        }
    )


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

    def test_a_skipped_visit_has_no_times(self):
        tables = make_tables(
            {"t1": ("p1", "In service")},
            [("t1", "s1", 0), ("t1", "s3", 4)],
        )
        t1 = run(attach_pattern_stops(tables, trip_stop_rows({"t1": PATTERN})), "t1")
        skipped = t1.loc[t1["stop_id"] == "s2"].iloc[0]
        assert skipped["schedule_relationship"] == "Skipped"
        for column in ("actual_arrival_time", "actual_departure_time", "schedule_arrival_time"):
            assert pd.isna(skipped[column]), column
        assert skipped["pattern_id"] == "p1"
        assert skipped["service_date"] == SAMPLE_DATE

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

    def test_nothing_is_added_outside_the_served_range(self):
        # the trip was first recorded at s2 and last at s4: whether it ran s1,
        # s5 and s6 at all is unknown (short turn, swap, edge of the extract)
        tables = make_tables(
            {"t1": ("p1", "In service")},
            [("t1", "s2", 0), ("t1", "s4", 4)],
        )
        t1 = run(attach_pattern_stops(tables, trip_stop_rows({"t1": PATTERN})), "t1")
        assert t1["stop_id"].tolist() == ["s2", "s3", "s4"]
        assert t1["trip_stop_sequence"].tolist() == [1, 2, 3]
        assert t1["scheduled_stop_sequence"].tolist() == [2, 3, 4]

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
        assert t1["stop_id"].tolist() == ["s1", "s2", "x9", "s3", "s4"]
        assert t1["schedule_relationship"].tolist() == [
            "Scheduled", "Scheduled", "Scheduled", "Skipped", "Scheduled",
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
        assert run(attached, "t1")["stop_id"].tolist() == ["s1", "s2", "s3", "s4"]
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
