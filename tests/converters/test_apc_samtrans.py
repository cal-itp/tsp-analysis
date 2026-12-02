"""SamTrans APC extract -> TIDES stop_visits and trips_performed.

Every fixture under fixtures/apc/ is a handful of rows copied verbatim from the
September 2025 extract, chosen for one quirk of the APC export each. See
README.md for what each one holds.
"""

from __future__ import annotations

import datetime
from pathlib import Path

import pandas as pd
import pytest

from converters import apc_samtrans
from converters.schema import (
    STOP_VISITS,
    TRIPS_PERFORMED,
    TidesTables,
    read_parquet,
    validate_tables,
    write_parquet,
)

FIXTURES = Path(__file__).parent / "fixtures" / "apc"
ALL_FIXTURES = [
    "basic.csv",
    "overnight.csv",
    "non_revenue.csv",
    "duplicates.csv",
    "multi_vehicle.csv",
    "trip_id_reused.csv",
    "back_to_back.csv",
    "bunched.csv",
    "split_month_sep.csv",
    "split_month_oct.csv",
    "turnaround.csv",
    "midnight_tail.csv",
    "stray_record.csv",
]


def ts(value: str) -> pd.Timestamp:
    return pd.Timestamp(value)


def day(value: str) -> datetime.date:
    return datetime.date.fromisoformat(value)


def convert(*names: str, route: str | None = None) -> TidesTables:
    return apc_samtrans.convert([FIXTURES / name for name in names], route=route)


def visit(tables: TidesTables, trip_id: str, stop_id: str) -> pd.Series:
    """The one stop visit of a performed trip at a stop."""
    stop_visits = tables.stop_visits
    rows = stop_visits.loc[
        (stop_visits["trip_id_performed"] == trip_id)
        & (stop_visits["stop_id"] == stop_id)
    ]
    assert len(rows) == 1, f"expected one visit of {trip_id} at {stop_id}"
    return rows.iloc[0]


def trip(tables: TidesTables, trip_id: str) -> pd.Series:
    """The one performed trip with this id."""
    rows = tables.trips_performed.loc[
        tables.trips_performed["trip_id_performed"] == trip_id
    ]
    assert len(rows) == 1, f"expected one performed trip {trip_id}"
    return rows.iloc[0]


class TestOutputShape:
    @pytest.mark.parametrize("name", ALL_FIXTURES)
    def test_is_valid_tides(self, name):
        tables = convert(name)
        validate_tables(tables)
        assert tuple(tables.stop_visits.columns) == STOP_VISITS.columns
        assert tuple(tables.trips_performed.columns) == TRIPS_PERFORMED.columns

    def test_all_fixtures_together(self):
        validate_tables(convert(*ALL_FIXTURES))

    def test_reads_a_single_path(self):
        tables = apc_samtrans.convert(FIXTURES / "basic.csv")
        assert len(tables.stop_visits) == 3
        assert len(tables.trips_performed) == 1

    def test_fields_filled_later_are_null(self):
        # pattern_id and scheduled_stop_sequence come from the warehouse,
        # timepoint from the timepoints list
        tables = convert(*ALL_FIXTURES)
        assert tables.stop_visits["pattern_id"].isna().all()
        assert tables.stop_visits["scheduled_stop_sequence"].isna().all()
        assert tables.stop_visits["timepoint"].isna().all()
        assert tables.trips_performed["pattern_id"].isna().all()

    def test_the_apc_alone_records_only_served_stops(self):
        # a stop passed without opening the doors leaves no record; skipped
        # visits are added later, against the GTFS pattern
        tables = convert(*ALL_FIXTURES)
        assert set(tables.stop_visits["schedule_relationship"].dropna()) == {"Scheduled"}


class TestStopVisitMapping:
    @pytest.fixture
    def tables(self):
        return convert("basic.csv")

    def test_identifiers(self, tables):
        row = visit(tables, "4001100", "347609")
        assert row["service_date"] == day("2025-09-02")

    def test_arrival_and_departure_are_door_open_and_close(self, tables):
        row = visit(tables, "4001100", "347609")
        assert row["actual_arrival_time"] == ts("2025-09-02 16:30:06")
        assert row["actual_departure_time"] == ts("2025-09-02 16:35:09")

    def test_scheduled(self, tables):
        assert (tables.stop_visits["schedule_relationship"] == "Scheduled").all()

    def test_sequence_follows_the_stops_served(self, tables):
        ordered = tables.stop_visits.sort_values("trip_stop_sequence")
        assert ordered["stop_id"].tolist() == ["347609", "346046", "346049"]
        assert ordered["trip_stop_sequence"].tolist() == [1, 2, 3]


class TestTripsPerformed:
    def test_one_row_per_vehicle_trip(self):
        row = trip(convert("basic.csv"), "4001100")
        assert row["service_date"] == day("2025-09-02")
        # the GTFS trip id is not in the APC: the warehouse fills it
        assert pd.isna(row["trip_id_scheduled"])
        assert row["vehicle_id"] == "823"
        assert row["trip_type"] == "In service"
        assert row["schedule_relationship"] == "Scheduled"

    def test_overnight_trips_sit_on_their_service_date(self):
        tables = convert("overnight.csv")
        assert trip(tables, "2927061")["service_date"] == day("2025-08-31")
        assert trip(tables, "4007126")["vehicle_id"] == "443"


class TestScheduledArrival:
    def test_takes_the_clock_time_onto_the_service_date(self):
        # sched_time is published as 2025-07-16 16:35 -- the date is the
        # schedule's, not the trip's
        row = visit(convert("basic.csv"), "4001100", "347609")
        assert row["schedule_arrival_time"] == ts("2025-09-02 16:35:00")

    def test_a_stop_with_no_schedule_is_null(self):
        # a stop off the timetable has sched_time set to the APC timestamp itself
        tables = convert("basic.csv")
        assert pd.isna(visit(tables, "4001100", "346046")["schedule_arrival_time"])
        assert pd.isna(visit(tables, "4001100", "346049")["schedule_arrival_time"])

    def test_late_evening_stays_on_the_service_date(self):
        row = visit(convert("overnight.csv"), "2927061", "341105")
        assert row["schedule_arrival_time"] == ts("2025-08-31 23:58:00")

    def test_past_midnight_rolls_onto_the_next_day(self):
        # scheduled 00:04 on a trip listed under 8/31: that is the early hours of
        # 9/1, not the start of 8/31
        row = visit(convert("overnight.csv"), "4007126", "332019")
        assert row["schedule_arrival_time"] == ts("2025-09-01 00:04:00")


class TestServiceDate:
    def test_comes_from_the_transit_date_not_the_clock(self):
        row = visit(convert("overnight.csv"), "4007126", "332019")
        assert row["service_date"] == day("2025-08-31")
        assert row["actual_arrival_time"] == ts("2025-09-01 00:00:18")

    def test_a_visit_straddling_midnight_keeps_both_times(self):
        row = visit(convert("overnight.csv"), "2927061", "341105")
        assert row["actual_arrival_time"] == ts("2025-08-31 23:59:58")
        assert row["actual_departure_time"] == ts("2025-09-01 00:00:10")


class TestNonRevenue:
    @pytest.fixture
    def tables(self):
        return convert("non_revenue.csv")

    def test_route_zero_trip_is_dropped_as_an_artifact(self, tables):
        # 9966040's only record is route 0 with no stop: no trip was run
        assert not (tables.trips_performed["trip_id_performed"] == "9966040").any()
        assert not (tables.stop_visits["trip_id_performed"] == "9966040").any()

    def test_a_dropped_trip_is_reported(self):
        report = apc_samtrans.convert_with_report(
            apc_samtrans.read_extract(FIXTURES / "non_revenue.csv")
        ).dropped_trips
        assert report[
            ["service_date", "trip_number", "records", "routes", "reason"]
        ].values.tolist() == [[day("2025-08-31"), "9966040", 1, "0", "headsign cleared"]]

    def test_every_trip_left_is_in_service(self, tables):
        assert (tables.trips_performed["trip_type"] == "In service").all()
        assert (tables.trips_performed["schedule_relationship"] == "Scheduled").all()

    def test_a_record_with_no_stop_is_not_a_visit(self, tables):
        # trip 4001100 has a bs_id 0 record before its first stop: the trip is
        # still revenue service, the record just is not a stop visit
        assert trip(tables, "4001100")["trip_type"] == "In service"
        visits = tables.stop_visits.loc[
            tables.stop_visits["trip_id_performed"] == "4001100"
        ]
        assert visits["stop_id"].tolist() == ["347609"]
        assert visits["trip_stop_sequence"].tolist() == [1]

    def test_a_record_with_no_trip_is_dropped(self, tables):
        # ext_trip_id 0 cannot be placed on any trip, and both tables key on it
        assert not (tables.stop_visits["stop_id"] == "331546").any()
        assert tables.trips_performed["trip_id_performed"].tolist() == ["4001100"]


class TestDuplicates:
    @pytest.fixture
    def tables(self):
        return convert("duplicates.csv")

    def test_two_stops_sharing_a_sequence_stay_apart(self, tables):
        # the APC counter did not advance between these two stops
        visits = tables.stop_visits.loc[
            tables.stop_visits["trip_id_performed"] == "1217005"
        ].sort_values("trip_stop_sequence")
        assert visits["stop_id"].tolist() == ["332043", "311068"]
        assert visits["trip_stop_sequence"].tolist() == [1, 2]

    def test_a_repeated_stop_keeps_the_latest_record(self, tables):
        # bus 2910 ended trip 1171001 at Moonridge Apts at 06:34, and the APC
        # filed that door event under its next trip 1171008 too. The bus then ran
        # a route 18 trip and came back to start 1171008 at 08:24. Of the two
        # records at Moonridge, the later one is the trip's real visit
        row = visit(tables, "1171008", "315608")
        assert row["actual_arrival_time"] == ts("2025-09-26 08:24:53")
        assert row["actual_departure_time"] == ts("2025-09-26 08:25:56")
        assert row["schedule_arrival_time"] == ts("2025-09-26 08:08:00")
        assert row["trip_stop_sequence"] == 1

    def test_the_copied_trip_keeps_its_own_record(self, tables):
        # 1171001's final stop is untouched; with the copy dropped it is no
        # longer shared, so it is not treated as a turnaround either
        row = visit(tables, "1171001", "315608")
        assert row["actual_arrival_time"] == ts("2025-09-26 06:34:25")
        assert row["actual_departure_time"] == ts("2025-09-26 06:40:21")
        assert row["schedule_arrival_time"] == ts("2025-09-26 06:35:00")

    def test_counts(self, tables):
        assert len(tables.stop_visits) == 4
        assert len(tables.trips_performed) == 3


class TestMultipleVehicles:
    @pytest.fixture
    def tables(self):
        # basic.csv's trip ran on one vehicle, so it keeps its plain id
        return convert("multi_vehicle.csv", "basic.csv")

    def test_each_vehicle_is_its_own_performed_trip(self, tables):
        for vehicle in ("854", "527"):
            row = trip(tables, f"1227042-{vehicle}")
            assert row["vehicle_id"] == vehicle
            assert row["trip_type"] == "In service"

    def test_every_vehicle_keeps_the_trip_number(self, tables):
        trips = tables.trips_performed.sort_values("trip_id_performed")
        numbers = apc_samtrans.trip_numbers(trips)
        assert dict(zip(trips["trip_id_performed"], numbers)) == {
            "1227042-527": "1227042",
            "1227042-854": "1227042",
            "4001100": "4001100",
        }

    def test_each_keeps_its_own_visit(self, tables):
        assert visit(tables, "1227042-527", "334620")[
            "actual_arrival_time"
        ] == ts("2025-09-01 18:06:08")
        assert visit(tables, "1227042-854", "334620")[
            "actual_arrival_time"
        ] == ts("2025-09-01 18:28:53")

    def test_a_single_vehicle_trip_keeps_its_id(self, tables):
        assert trip(tables, "4001100")["trip_id_performed"] == "4001100"


def visits_of(tables: TidesTables, trip_id: str, service_date: str | None = None):
    """A performed trip's stop visits, in sequence order."""
    stop_visits = tables.stop_visits
    rows = stop_visits.loc[stop_visits["trip_id_performed"] == trip_id]
    if service_date is not None:
        rows = rows.loc[rows["service_date"] == day(service_date)]
    return rows.sort_values("trip_stop_sequence")


class TestTripIdReusedAcrossDates:
    """Trip 4001002 ran on bus 463 on 9/2 and on bus 531 on 9/3."""

    @pytest.fixture
    def tables(self):
        return convert("trip_id_reused.csv")

    def test_one_performed_trip_per_date(self, tables):
        trips = tables.trips_performed.sort_values("service_date")
        assert trips["service_date"].tolist() == [day("2025-09-02"), day("2025-09-03")]
        assert trips["vehicle_id"].tolist() == ["463", "531"]

    def test_one_bus_a_day_is_not_several_vehicles(self, tables):
        # the vehicle count is per service date: a different bus on another day
        # must not earn the -<vehicle> suffix
        assert set(tables.trips_performed["trip_id_performed"]) == {"4001002"}
        assert set(apc_samtrans.trip_numbers(tables.trips_performed)) == {"4001002"}

    def test_each_date_is_sequenced_on_its_own(self, tables):
        first = visits_of(tables, "4001002", "2025-09-02")
        second = visits_of(tables, "4001002", "2025-09-03")
        assert first["stop_id"].tolist() == ["347609", "343608"]
        assert first["trip_stop_sequence"].tolist() == [1, 2]
        assert second["stop_id"].tolist() == ["346046", "344636"]
        assert second["trip_stop_sequence"].tolist() == [1, 2]


class TestBackToBackTrips:
    """Bus 910 ends trip 4001114 at Daly City BART bay 3 at 20:16, then starts
    trip 1241057 from the same bay at 21:09."""

    @pytest.fixture
    def tables(self):
        return convert("back_to_back.csv")

    def test_two_trips_on_one_bus(self, tables):
        trips = tables.trips_performed.sort_values("trip_id_performed")
        assert trips["trip_id_performed"].tolist() == ["1241057", "4001114"]
        assert trips["vehicle_id"].tolist() == ["910", "910"]

    def test_the_shared_stop_is_not_merged_across_trips(self, tables):
        # consecutive records at one stop merge only within a trip; across trips
        # they would make a 53 minute dwell out of a layover
        ending = visit(tables, "4001114", "332019")
        assert ending["actual_arrival_time"] == ts("2025-09-04 20:16:02")
        assert ending["actual_departure_time"] == ts("2025-09-04 20:16:29")
        starting = visit(tables, "1241057", "332019")
        assert starting["actual_arrival_time"] == ts("2025-09-04 21:09:30")
        assert starting["actual_departure_time"] == ts("2025-09-04 21:09:38")

    def test_each_trip_is_sequenced_on_its_own(self, tables):
        ending = visits_of(tables, "4001114")
        assert ending["stop_id"].tolist() == ["332171", "332019"]
        assert ending["trip_stop_sequence"].tolist() == [1, 2]
        starting = visits_of(tables, "1241057")
        assert starting["stop_id"].tolist() == ["332019", "332537"]
        assert starting["trip_stop_sequence"].tolist() == [1, 2]


class TestBunchedTrips:
    """Trips 4001029 (bus 819) and 4001031 (bus 818) ran together on 9/2, at
    El Camino & Trousdale within 2 s of each other and at Poplar within 5 s, so
    their records alternate in the file."""

    @pytest.fixture
    def tables(self):
        return convert("bunched.csv")

    def test_each_trip_keeps_its_own_visits(self, tables):
        assert visit(tables, "4001029", "340058")["actual_arrival_time"] == ts(
            "2025-09-02 08:27:39"
        )
        assert visit(tables, "4001031", "340058")["actual_arrival_time"] == ts(
            "2025-09-02 08:27:37"
        )
        assert visit(tables, "4001031", "341156")["actual_arrival_time"] == ts(
            "2025-09-02 08:39:59"
        )
        assert visit(tables, "4001029", "341156")["actual_arrival_time"] == ts(
            "2025-09-02 08:40:04"
        )

    def test_each_trip_is_sequenced_on_its_own(self, tables):
        for trip_id in ("4001029", "4001031"):
            visits = visits_of(tables, trip_id)
            assert visits["stop_id"].tolist() == ["340058", "341156"], trip_id
            assert visits["trip_stop_sequence"].tolist() == [1, 2], trip_id

    def test_each_trip_keeps_its_own_bus(self, tables):
        assert trip(tables, "4001029")["vehicle_id"] == "819"
        assert trip(tables, "4001031")["vehicle_id"] == "818"


class TestTurnaround:
    """Route 120, bus 1006: trip 1201022 ends at Brunswick St & Templeton Ave
    (doors open 08:33:44-08:35:07, scheduled 08:23) and trip 1201027 leaves from
    the same door event (scheduled 08:35). One event, two trips."""

    @pytest.fixture
    def tables(self):
        return convert("turnaround.csv")

    def test_the_ending_trip_keeps_both_times(self, tables):
        row = visit(tables, "1201022", "332048")
        assert row["actual_arrival_time"] == ts("2025-09-02 08:33:44")
        assert row["actual_departure_time"] == ts("2025-09-02 08:35:07")
        assert row["schedule_arrival_time"] == ts("2025-09-02 08:23:00")

    def test_the_starting_trip_has_no_arrival(self, tables):
        # the bus arrived as 1201022; as 1201027 it only departed. Using the
        # door open would make 1201027 look 76 s early when it left 7 s late
        row = visit(tables, "1201027", "332048")
        assert pd.isna(row["actual_arrival_time"])
        assert row["actual_departure_time"] == ts("2025-09-02 08:35:07")
        assert row["schedule_arrival_time"] == ts("2025-09-02 08:35:00")
        assert row["trip_stop_sequence"] == 1

    def test_the_rest_of_each_trip_is_untouched(self, tables):
        assert visit(tables, "1201022", "332544")["actual_arrival_time"] == ts(
            "2025-09-02 08:18:59"
        )
        assert visit(tables, "1201027", "331430")["actual_arrival_time"] == ts(
            "2025-09-02 08:36:57"
        )
        for trip_id in ("1201022", "1201027"):
            assert visits_of(tables, trip_id)["trip_stop_sequence"].tolist() == [1, 2]

    def test_seen_without_the_ending_trip_it_cannot_be_told_apart(self):
        # a shared event is only recognisable with both trips in the input --
        # another reason the runbook converts the whole extract at once
        rows = pd.read_csv(FIXTURES / "turnaround.csv", dtype=str)
        alone = apc_samtrans.convert_frame(rows.loc[rows["ext_trip_id"] == "1201027"])
        row = visit(alone, "1201027", "332048")
        assert row["actual_arrival_time"] == ts("2025-09-02 08:33:44")


class TestTripSplitAcrossMonthlyFiles:
    """The extracts are split by the clock, not by service date: trip 2921095
    (service date 9/30) serves SFO terminals A and 2 before midnight, so in the
    September file, and terminals 3 and G after it, so in the October file."""

    SPLIT = ("split_month_sep.csv", "split_month_oct.csv")

    def test_both_files_make_one_trip(self):
        tables = convert(*self.SPLIT)
        assert len(tables.trips_performed) == 1
        row = trip(tables, "2921095")
        assert row["service_date"] == day("2025-09-30")
        assert row["vehicle_id"] == "847"

    def test_sequence_runs_on_across_the_files(self):
        visits = visits_of(convert(*self.SPLIT), "2921095")
        assert visits["stop_id"].tolist() == ["335637", "335503", "335162", "335620"]
        assert visits["trip_stop_sequence"].tolist() == [1, 2, 3, 4]

    def test_the_visit_at_midnight_keeps_both_times(self):
        # filed under October by its door close, but opened on 9/30
        row = visit(convert(*self.SPLIT), "2921095", "335162")
        assert row["actual_arrival_time"] == ts("2025-09-30 23:59:38")
        assert row["actual_departure_time"] == ts("2025-10-01 00:00:29")

    def test_file_order_does_not_matter(self):
        forward = convert(*self.SPLIT)
        backward = convert(*reversed(self.SPLIT))
        for a, b in zip(forward, backward):
            pd.testing.assert_frame_equal(
                a.sort_values(list(a.columns[:3])).reset_index(drop=True),
                b.sort_values(list(b.columns[:3])).reset_index(drop=True),
            )

    def test_one_month_alone_holds_only_part_of_the_trip(self):
        # why the runbook converts every month in one call
        assert len(convert("split_month_sep.csv").stop_visits) == 2
        october = visits_of(convert("split_month_oct.csv"), "2921095")
        assert october["trip_stop_sequence"].tolist() == [1, 2]


class TestFilterRoute:
    def test_keeps_one_routes_trips_and_their_visits(self):
        # basic.csv and bunched.csv are ECR (400); duplicates.csv is routes 121/117
        tables = convert("basic.csv", "bunched.csv", "duplicates.csv", route="400")
        validate_tables(tables)
        assert sorted(tables.trips_performed["trip_id_performed"]) == [
            "4001029",
            "4001031",
            "4001100",
        ]
        assert set(tables.stop_visits["trip_id_performed"]) == {
            "4001029",
            "4001031",
            "4001100",
        }

    def test_matches_the_route_exactly(self):
        # route 12 must not pick up route 121's trip 1217005
        assert convert("duplicates.csv", route="12").trips_performed.empty
        tables = convert("duplicates.csv", route="121")
        assert set(tables.trips_performed["trip_id_performed"]) == {"1217005"}

    def test_drops_records_after_the_headsign_is_cleared(self):
        # midnight_tail.csv: bus 453 runs 4001142 from 23:54 on 10/2; after
        # midnight its records turn route 0 under service date 10/3, where bus
        # 471 runs 4001142 that night. The tail is not a trip, nor a second bus
        # on 10/3's run, with or without the route filter
        expected = [
            [day("2025-10-02"), "4001142", "453"],
            [day("2025-10-03"), "4001142", "471"],
        ]
        for route in (None, "400"):
            trips = convert("midnight_tail.csv", route=route).trips_performed
            assert trips[["service_date", "trip_id_performed", "vehicle_id"]].values.tolist() == expected

    def test_reports_the_tail_unless_the_route_filter_took_it(self):
        raw = apc_samtrans.read_extract(FIXTURES / "midnight_tail.csv")
        report = apc_samtrans.convert_with_report(raw).dropped_trips
        assert report[["service_date", "trip_number", "vehicle_id", "records", "reason"]].values.tolist() == [
            [day("2025-10-03"), "4001142", "453", 2, "headsign cleared"]
        ]
        # route 0 records are not route 400's: the route filter already drops them
        assert apc_samtrans.convert_with_report(raw, route="400").dropped_trips.empty

    def test_a_record_on_the_route_but_at_no_stop_is_not_a_trip(self):
        # stray_record.csv: bus 436 has one route 400 record with no stop under
        # 4001142 on 9/16, where bus 444 runs 4001142 that night
        raw = apc_samtrans.read_extract(FIXTURES / "stray_record.csv")
        result = apc_samtrans.convert_with_report(raw, route="400")
        trips = result.tables.trips_performed
        assert trips[["trip_id_performed", "vehicle_id"]].values.tolist() == [["4001142", "444"]]
        assert result.dropped_trips[
            ["service_date", "trip_number", "vehicle_id", "records", "routes", "ons", "offs", "reason"]
        ].values.tolist() == [[day("2025-09-16"), "4001142", "436", 1, "400", 2, 2, "no stop"]]

    def test_keeps_every_stop_visit_of_the_route(self):
        # the route-0 records carry no stop, so filtering loses no visit
        unfiltered = convert("midnight_tail.csv").stop_visits
        filtered = convert("midnight_tail.csv", route="400").stop_visits
        assert len(filtered) == len(unfiltered) == 4


class TestFilterDates:
    def test_keeps_trips_and_visits_on_the_given_service_dates(self):
        # trip_id_reused.csv runs scheduled trip 4001002 on 9/2 and again on 9/3
        tables = apc_samtrans.filter_dates(
            convert("trip_id_reused.csv", "duplicates.csv"), ["2025-09-03"]
        )
        validate_tables(tables)
        assert tables.trips_performed["service_date"].tolist() == [
            datetime.date(2025, 9, 3)
        ]
        assert set(tables.stop_visits["service_date"]) == {datetime.date(2025, 9, 3)}

    def test_keeps_a_trip_past_midnight_whole(self):
        # overnight.csv: service date 8/31, calls continue after midnight
        tables = convert("overnight.csv")
        kept = apc_samtrans.filter_dates(tables, [datetime.date(2025, 8, 31)])
        assert len(kept.stop_visits) == len(tables.stop_visits)
        assert apc_samtrans.filter_dates(tables, ["2025-09-01"]).stop_visits.empty


class TestParquet:
    def test_round_trips(self, tmp_path):
        tables = convert(*ALL_FIXTURES)
        write_parquet(tables, str(tmp_path))
        read_back = read_parquet(str(tmp_path))
        pd.testing.assert_frame_equal(read_back.stop_visits, tables.stop_visits)
        pd.testing.assert_frame_equal(
            read_back.trips_performed, tables.trips_performed
        )
