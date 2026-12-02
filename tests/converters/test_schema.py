"""The TIDES contract: the tables are what the vendored spec says they are."""

from __future__ import annotations

import datetime
import json

import pandas as pd
import pytest

from converters.schema import (
    SPEC_DIR,
    STOP_VISITS,
    TRIPS_PERFORMED,
    TidesTables,
    empty_tables,
    load_table,
    read_parquet,
    validate_table,
    validate_tables,
    write_parquet,
)

SERVICE_DATE = datetime.date(2025, 9, 2)


def spec(name: str) -> dict:
    return json.loads((SPEC_DIR / f"{name}.schema.json").read_text())


def rows(table, *records) -> pd.DataFrame:
    """A frame of this table from partial records; the rest is null."""
    return table.conform(pd.DataFrame(list(records), columns=list(table.columns)))


def trips(*records) -> pd.DataFrame:
    defaults = {
        "service_date": SERVICE_DATE,
        "trip_id_performed": "t1",
        "vehicle_id": "v1",
        "trip_id_scheduled": "t1",
        "trip_type": "In service",
        "schedule_relationship": "Scheduled",
    }
    return rows(TRIPS_PERFORMED, *[{**defaults, **r} for r in records or [{}]])


def visits(*records) -> pd.DataFrame:
    defaults = {
        "service_date": SERVICE_DATE,
        "trip_id_performed": "t1",
        "trip_stop_sequence": 1,
        "stop_id": "s1",
        "schedule_relationship": "Scheduled",
    }
    return rows(STOP_VISITS, *[{**defaults, **r} for r in records or [{}]])


class TestAgainstTheSpec:
    @pytest.mark.parametrize("table", [STOP_VISITS, TRIPS_PERFORMED])
    def test_every_column_is_a_spec_field(self, table):
        fields = {field["name"] for field in spec(table.name)["fields"]}
        assert set(table.columns) <= fields

    @pytest.mark.parametrize("table", [STOP_VISITS, TRIPS_PERFORMED])
    def test_carries_the_primary_key_and_required_fields(self, table):
        table_spec = spec(table.name)
        required = {
            field["name"]
            for field in table_spec["fields"]
            if field.get("constraints", {}).get("required")
        }
        assert set(table_spec["primaryKey"]) <= set(table.columns)
        assert required <= set(table.columns)

    def test_enumerations_are_per_table(self):
        # the two tables allow different schedule_relationship values
        assert "Skipped" in STOP_VISITS.enums["schedule_relationship"]
        assert "Skipped" not in TRIPS_PERFORMED.enums["schedule_relationship"]
        assert "Other not in service" in TRIPS_PERFORMED.enums["trip_type"]

    def test_service_date_is_a_date(self):
        assert str(STOP_VISITS.dtypes["service_date"]) == "date32[day][pyarrow]"

    @pytest.mark.parametrize(
        "name, column",
        [
            # vehicle_locations fields: not stop visits
            ("stop_visits", "current_status"),
            ("stop_visits", "latitude"),
            ("stop_visits", "trip_type"),
            # a stop_visits field, but not a trips_performed one
            ("trips_performed", "stop_id"),
        ],
    )
    def test_a_column_outside_the_spec_is_refused(self, name, column):
        with pytest.raises(ValueError, match=column):
            load_table(name, ["service_date", column])

    def test_a_missing_required_field_is_refused(self):
        with pytest.raises(ValueError, match="vehicle_id"):
            load_table("trips_performed", ["service_date", "trip_id_performed"])


class TestValidateTable:
    def test_accepts_empty_tables(self):
        validate_tables(empty_tables())

    def test_accepts_well_formed_rows(self):
        validate_tables(TidesTables(visits(), trips()))

    def test_accepts_columns_in_any_order(self):
        frame = visits()
        validate_table(frame[frame.columns[::-1]], STOP_VISITS)

    def test_rejects_a_wrong_dtype(self):
        frame = visits()
        frame["stop_id"] = frame["stop_id"].astype(object)
        with pytest.raises(ValueError, match="dtype"):
            validate_table(frame, STOP_VISITS)

    def test_rejects_a_null_required_field(self):
        with pytest.raises(ValueError, match="vehicle_id"):
            validate_table(trips({"vehicle_id": None}), TRIPS_PERFORMED)

    def test_rejects_a_repeated_primary_key(self):
        with pytest.raises(ValueError, match="primary key"):
            validate_table(visits({}, {"stop_id": "s2"}), STOP_VISITS)

    @pytest.mark.parametrize("value", ["Other", "Revenue"])
    def test_rejects_a_trip_type_outside_tides(self, value):
        with pytest.raises(ValueError, match="trip_type"):
            validate_table(trips({"trip_type": value}), TRIPS_PERFORMED)

    def test_rejects_a_stop_visit_relationship_on_a_trip(self):
        with pytest.raises(ValueError, match="schedule_relationship"):
            validate_table(
                trips({"schedule_relationship": "Skipped"}), TRIPS_PERFORMED
            )

    def test_rejects_a_stop_visit_without_its_trip(self):
        with pytest.raises(ValueError, match="no performed trip"):
            validate_tables(TidesTables(visits({"trip_id_performed": "t2"}), trips()))


# TIDES fields this project does not use, as the spec (tides-transit.org, commit
# d887d42) defines them. Pinned here so a spec update that adds or drops one is
# noticed.
UNUSED_STOP_VISITS_FIELDS = {
    "vehicle_id",
    "dwell",
    "schedule_departure_time",
    "distance",
    "boarding_1",
    "alighting_1",
    "boarding_2",
    "alighting_2",
    "departure_load",
    "door_open",
    "door_close",
    "door_status",
    "ramp_deployed_time",
    "ramp_failure",
    "kneel_deployed_time",
    "lift_deployed_time",
    "bike_rack_deployed",
    "bike_load",
    "revenue",
    "number_of_transactions",
}
UNUSED_TRIPS_PERFORMED_FIELDS = {
    "route_id",
    "route_type",
    "ntd_mode",
    "route_type_agency",
    "shape_id",
    "direction_id",
    "operator_id",
    "block_id",
    "trip_start_stop_id",
    "trip_end_stop_id",
    "schedule_trip_start",
    "schedule_trip_end",
    "actual_trip_start",
    "actual_trip_end",
}


def with_every_spec_field(frame: pd.DataFrame, table) -> pd.DataFrame:
    """The frame widened to the whole spec table, extras null at spec dtypes.

    The extras go in front, so the project's columns are not where they would be.
    """
    extras = pd.DataFrame(
        {
            column: pd.Series([None] * len(frame), dtype=table.dtypes[column])
            for column in table.optional_columns
        },
        index=frame.index,
    )
    return pd.concat([extras, frame], axis=1)


class TestFieldsThisProjectDoesNotUse:
    def test_they_are_the_rest_of_the_spec(self):
        assert set(STOP_VISITS.optional_columns) == UNUSED_STOP_VISITS_FIELDS
        assert set(TRIPS_PERFORMED.optional_columns) == UNUSED_TRIPS_PERFORMED_FIELDS

    def test_a_full_spec_file_is_accepted(self):
        tables = TidesTables(
            with_every_spec_field(visits(), STOP_VISITS),
            with_every_spec_field(trips(), TRIPS_PERFORMED),
        )
        validate_tables(tables)

    def test_a_few_extra_fields_with_values_are_accepted(self):
        frame = visits()
        frame["boarding_1"] = pd.array([3], dtype="Int64")
        frame["door_status"] = pd.array(["All doors opened"], dtype="string")
        validate_table(frame, STOP_VISITS)

    @pytest.mark.parametrize("column", STOP_VISITS.columns)
    def test_a_full_spec_file_missing_a_stop_visits_column_fails(self, column):
        frame = with_every_spec_field(visits(), STOP_VISITS).drop(columns=column)
        with pytest.raises(ValueError, match=f"missing columns \\['{column}'\\]"):
            validate_table(frame, STOP_VISITS)

    @pytest.mark.parametrize("column", TRIPS_PERFORMED.columns)
    def test_a_full_spec_file_missing_a_trips_performed_column_fails(self, column):
        frame = with_every_spec_field(trips(), TRIPS_PERFORMED).drop(columns=column)
        with pytest.raises(ValueError, match=f"missing columns \\['{column}'\\]"):
            validate_table(frame, TRIPS_PERFORMED)

    def test_a_column_outside_tides_fails(self):
        frame = visits()
        frame["bs_lname"] = pd.array(["Somewhere"], dtype="string")
        with pytest.raises(ValueError, match="outside TIDES: \\['bs_lname'\\]"):
            validate_table(frame, STOP_VISITS)

    def test_a_field_from_the_other_table_fails(self):
        # trip_type is a trips_performed field, not a stop_visits one
        frame = visits()
        frame["trip_type"] = pd.array(["In service"], dtype="string")
        with pytest.raises(ValueError, match="outside TIDES"):
            validate_table(frame, STOP_VISITS)

    def test_an_extra_field_at_the_wrong_type_fails(self):
        frame = visits()
        frame["boarding_1"] = pd.array(["three"], dtype="string")
        with pytest.raises(ValueError, match="boarding_1"):
            validate_table(frame, STOP_VISITS)

    def test_an_extra_field_outside_its_enumeration_fails(self):
        frame = visits()
        frame["door_status"] = pd.array(["Ajar"], dtype="string")
        with pytest.raises(ValueError, match="door_status"):
            validate_table(frame, STOP_VISITS)

    def test_conform_keeps_extra_spec_fields_and_drops_the_rest(self):
        frame = visits().assign(boarding_1=3, bs_lname="Somewhere")
        conformed = STOP_VISITS.conform(frame)
        assert list(conformed.columns) == [*STOP_VISITS.columns, "boarding_1"]
        assert conformed["boarding_1"].dtype == STOP_VISITS.dtypes["boarding_1"]

    def test_a_richer_parquet_file_reads_back_with_its_extras(self, tmp_path):
        stop_visits = with_every_spec_field(visits(), STOP_VISITS)
        stop_visits.to_parquet(tmp_path / "stop_visits.parquet", index=False)
        trips().to_parquet(tmp_path / "trips_performed.parquet", index=False)
        tables = read_parquet(str(tmp_path))
        assert list(tables.stop_visits.columns[: len(STOP_VISITS.columns)]) == list(
            STOP_VISITS.columns
        )
        assert set(tables.stop_visits.columns) == set(STOP_VISITS.spec_columns)

    def test_a_parquet_file_missing_a_metric_column_fails_to_read(self, tmp_path):
        visits().drop(columns="actual_arrival_time").to_parquet(
            tmp_path / "stop_visits.parquet", index=False
        )
        trips().to_parquet(tmp_path / "trips_performed.parquet", index=False)
        with pytest.raises(ValueError, match="missing columns \\['actual_arrival_time'\\]"):
            read_parquet(str(tmp_path))


class TestParquet:
    def test_round_trips_at_tides_types(self, tmp_path):
        tables = TidesTables(visits(), trips())
        write_parquet(tables, str(tmp_path / "out"))
        read_back = read_parquet(str(tmp_path / "out"))
        pd.testing.assert_frame_equal(read_back.stop_visits, tables.stop_visits)
        pd.testing.assert_frame_equal(
            read_back.trips_performed, tables.trips_performed
        )

    def test_service_date_is_stored_as_a_date(self, tmp_path):
        import pyarrow.parquet as pq

        write_parquet(TidesTables(visits(), trips()), str(tmp_path))
        schema = pq.read_schema(tmp_path / "stop_visits.parquet")
        assert str(schema.field("service_date").type) == "date32[day]"
