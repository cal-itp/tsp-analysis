"""TIDES stop_visits, from the converter run on the sample.

Each visit is sorted by where its stop comes from, on its own trip: the trip's
GTFS stop_times, the APC's records, or both. A visit is keyed by
(service_date, trip, stop), where the trip is TIDES ``ext_trip_id`` (see
``with_ext_trip_id``), GTFS ``trip_short_name`` or APC ``ext_trip_id``, and
the stop is TIDES and GTFS ``stop_id`` or APC ``bs_id``. ECR has no loops, and
the sample has no repeated APC records at a stop, so the key names one visit.
"""

from __future__ import annotations

import pandas as pd
import pytest

from tests.converters.helpers import NO_STOP, gtfs_stop_times, with_ext_trip_id

VISIT_KEY = ["service_date", "ext_trip_id", "stop_id"]
GTFS_KEY = ["service_date", "trip_short_name", "stop_id"]
APC_KEY = ["service_date", "ext_trip_id", "bs_id"]
TRIP_KEY = ["service_date", "trip_id_performed"]


def keys(frame: pd.DataFrame, columns: list[str]) -> pd.MultiIndex:
    """``frame``'s rows as keys, with every value as a string so keys from
    different sources compare."""
    return pd.MultiIndex.from_frame(frame[columns].astype(str))


@pytest.fixture(scope="module")
def stop_visits(converted) -> pd.DataFrame:
    return with_ext_trip_id(converted.tables.stop_visits)


@pytest.fixture(scope="module")
def gtfs(converted) -> pd.DataFrame:
    stops = gtfs_stop_times(converted)
    assert not stops.duplicated(
        GTFS_KEY
    ).any(), "Duplicate arrivals found in test GTFS-schedule stop times. Likely indicates loop trips, which aren't handled properly for now"
    return stops


@pytest.fixture(scope="module")
def apc(raw_on_route) -> pd.DataFrame:
    """The APC's records at a stop, as they are in the raw sample."""
    # a record not at a stop (bs_id NO_STOP) is no stop visit: the converter
    # makes none of it. The sample has 20 on route 400, sign-on pings and
    # bus 804 still signed on to 4001014 in the evening
    records = raw_on_route.loc[raw_on_route["bs_id"] != NO_STOP]
    # the converter keeps the last of a bus's records in a row at one stop;
    # the sample has none, so each record is one visit
    assert not records.duplicated(
        APC_KEY
    ).any(), "Duplicate arrivals found in test APC data. Likely indicates loop trips, which aren't handled properly for now"
    return records


@pytest.fixture(scope="module")
def sourced(stop_visits, gtfs, apc) -> pd.DataFrame:
    """Each stop visit with ``in_gtfs`` and ``in_apc``."""
    visit = keys(stop_visits, VISIT_KEY)
    return stop_visits.assign(
        in_gtfs=visit.isin(keys(gtfs, GTFS_KEY)),
        in_apc=visit.isin(keys(apc, APC_KEY)),
    )


def on_trips_with(converted, visits: pd.DataFrame, schedule_relationship: str):
    """Which visits belong to a performed trip with this schedule_relationship."""
    trips = converted.tables.trips_performed
    matching = trips.loc[trips["schedule_relationship"] == schedule_relationship]
    return keys(visits, TRIP_KEY).isin(keys(matching, TRIP_KEY))


class TestStopVisits:
    def test_one_per_stop_in_the_union_of_gtfs_and_apc(self, stop_visits, gtfs, apc):
        """
        n entries in stop visits
            = n rows in union(gtfs stop times, apc arrivals) merged on trip_short_name = ext_trip_id.
        """
        assert not stop_visits.duplicated(VISIT_KEY).any()
        # GTFS stop times of the trips in the output; trips outside the time
        # the sample covers are not (see test_trips_performed)
        trips = keys(stop_visits, ["service_date", "ext_trip_id"])
        gtfs_on_trips = gtfs.loc[
            keys(gtfs, ["service_date", "trip_short_name"]).isin(trips)
        ]
        expected = set(keys(gtfs_on_trips, GTFS_KEY)) | set(keys(apc, APC_KEY))
        got = keys(stop_visits, VISIT_KEY)
        assert len(got) == len(expected)
        assert set(got) == expected

    def test_schedule_arrival_time_is_gtfs(self, stop_visits, gtfs):
        """Output TIDES schedule_arrival_time matches gtfs schedule arrival time for all rows"""
        compared = stop_visits.merge(
            gtfs, left_on=VISIT_KEY, right_on=GTFS_KEY, suffixes=("", "_gtfs")
        )
        assert len(compared) > 0
        # GTFS arrival_time is seconds past midnight on the service date (past
        # 86400 after midnight): as a clock time, to compare with TIDES
        midnight = pd.to_datetime(compared["service_date"].astype(str))
        gtfs_arrival = midnight + pd.to_timedelta(
            compared["scheduled_arrival_sec"].astype("float64"), unit="s"
        )
        pd.testing.assert_series_equal(
            compared["schedule_arrival_time"].astype("datetime64[ns]"),
            gtfs_arrival.astype("datetime64[ns]"),
            check_names=False,
        )

    def test_actual_arrival_time_is_apc(self, stop_visits, apc):
        """Output TIDES actual_arrival_time matches apc open_date_time"""
        compared = stop_visits.merge(
            apc, left_on=VISIT_KEY, right_on=APC_KEY, suffixes=("", "_apc")
        )
        assert len(compared) == len(apc)
        pd.testing.assert_series_equal(
            compared["actual_arrival_time"].astype("datetime64[ns]"),
            compared["open_date_time"].astype("datetime64[ns]"),
            check_names=False,
        )

    def test_same_trips_as_trips_performed(self, stop_visits, converted):
        """n distinct(trip_id) in stop visits = n trip_id in trips performed"""
        trips = converted.tables.trips_performed
        # each performed trip once: a repeated one would make the counts below
        # differ, and a trip with no visits, or visits of no trip, the sets
        assert not trips.duplicated(TRIP_KEY).any()
        visited = keys(stop_visits, TRIP_KEY).unique()
        assert len(visited) == len(trips)
        assert set(visited) == set(keys(trips, TRIP_KEY))

    def test_in_gtfs_and_apc_is_scheduled(self, sourced):
        """Stop visits from both gtfs and apc are marked schedule_relationship=scheduled"""
        both = sourced.loc[sourced["in_gtfs"] & sourced["in_apc"]]
        assert len(both) > 0
        assert set(both["schedule_relationship"]) == {"Scheduled"}

    def test_only_in_gtfs_on_a_scheduled_trip_is_skipped(self, sourced, converted):
        """Stop visits from only gtfs are marked schedule_relationship = skipped if the trips_performed is scheduled"""
        gtfs_only = sourced.loc[
            sourced["in_gtfs"]
            & ~sourced["in_apc"]
            & on_trips_with(converted, sourced, "Scheduled")
        ]
        assert len(gtfs_only) > 0
        assert set(gtfs_only["schedule_relationship"]) == {"Skipped"}

    def test_only_in_gtfs_on_a_canceled_trip_is_missing(self, sourced, converted):
        """Stop visits from only gtfs are marked schedule_relationship = missing if the trips_performed is cancelled"""
        gtfs_only = sourced.loc[
            sourced["in_gtfs"]
            & ~sourced["in_apc"]
            & on_trips_with(converted, sourced, "Canceled")
        ]
        assert len(gtfs_only) > 0
        assert set(gtfs_only["schedule_relationship"]) == {"Missing"}

    def test_only_in_apc_on_a_trip_gtfs_lacks_is_added(self, sourced, gtfs):
        """Stop visits from only apc are marked schedule_relationship = added if trip is not present in gtfs"""
        not_in_gtfs = ~keys(sourced, ["service_date", "ext_trip_id"]).isin(
            keys(gtfs, ["service_date", "trip_short_name"])
        )
        apc_only = sourced.loc[sourced["in_apc"] & ~sourced["in_gtfs"] & not_in_gtfs]
        assert len(apc_only) > 0
        assert set(apc_only["schedule_relationship"]) == {"Added"}

    def test_a_listed_timepoint_is_a_timepoint(self, stop_visits, timepoints):
        """Trips are marked timepoint=true if a pattern_id, stop_id pair is in the timepoint list"""
        listed = stop_visits.merge(timepoints, on=["pattern_id", "stop_id"])
        assert len(listed) > 0
        assert listed["timepoint"].eq(True).all()

    def test_an_unlisted_stop_is_not_a_timepoint(self, stop_visits, timepoints):
        """Trips are marked timepoint=false in output TIDES if a pattern_id, stop_id pair is not in the timepoint list"""
        on_listed_pattern = stop_visits.loc[
            stop_visits["pattern_id"].isin(set(timepoints["pattern_id"])).fillna(False)
        ]
        listed = pd.MultiIndex.from_frame(timepoints[["pattern_id", "stop_id"]])
        unlisted = on_listed_pattern.loc[
            ~pd.MultiIndex.from_frame(
                on_listed_pattern[["pattern_id", "stop_id"]]
            ).isin(listed)
        ]
        assert len(unlisted) > 0
        assert unlisted["timepoint"].eq(False).all()

    def test_no_trips_on_the_route_gives_empty_output(self, converted_no_route):
        """Bad route id = empty file"""
        assert converted_no_route.tables.stop_visits.empty
