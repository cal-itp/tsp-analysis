# tests

One test per behaviour in the test-case sheet (one row per object under test,
one cell per test). Each test's docstring is its cell's text, verbatim. Every
test runs on one shared sample dataset, and each row's tests share a single
fixture that runs the function under test once.

| Sheet row | Tests | Fixture |
|---|---|---|
| Converter - trips performed | `converters/test_trips_performed.py` | `trips_performed` |
| Converter - stop visits | `converters/test_stop_visits.py` | `stop_visits` |
| Converter - stops | `converters/test_stops.py` | `stops` |
| Converter - shapes | `converters/test_shapes.py` | `shapes` |
| Metric - corridor speeds | `metrics/test_corridor_speed.py` | `corridor` |
| Metric - timepoint speeds in timepoint mode | `metrics/test_timepoint_speeds.py::TestTimepointSpeedsInTimepointMode` | `speeds` |
| Metric - timepoint speeds in stops mode | `metrics/test_timepoint_speeds.py::TestTimepointSpeedsInStopsMode` | `speeds` |
| Metric - expected wait | `metrics/test_expected_wait.py` | `expected_wait` |
| Metric - otp | `metrics/test_on_time_performance.py` | `on_time_performance` |

The converter row fixtures all build on `converted` (`converters/conftest.py`),
one run of `converters.pipeline.convert_apc`, the same function
`runbooks/convert_apc.py` runs. The empty-output tests use
`converted_no_route`, the same run for a route the sample has no record on.

## The sample (`data/`)

`data/raw/apc.csv` is 2,172 APC rows copied from the September extract:

- every record, on service date 2025-09-02, of every El Camino Real (route
  400) trip from the start of service to about 08:30, trip numbers 4001001
  to 4001045 (44 trips). The sample is dense: it holds every ECR trip that
  ran in the time it covers (04:02 to 11:36, the last record at a stop), so
  no trip is canceled just because the sample left it out. Covering trips
  that started up to 08:30 meant taking in the later ones scheduled wholly
  inside that span too, up to 4001045 (departed 09:23)
- the 10 records of route 250's trip 2501001, which the route filter must
  leave out
- two ECR trips on other service dates, which the converter's date filter
  (`service_dates=[2025-09-02]`) must leave out: 4001001 on 2025-09-03, a
  trip number the sample also has on 2025-09-02, and 4007125 of 2025-09-01,
  whose records all fall after midnight, on 2025-09-02's clock. A trip's
  service date is its `transit_date_time`, not its clock date

The metric cases are in Early AM, and each has trips on both sides of
07:00, so they check what puts a run in a day part: its departure (speeds),
its scheduled arrival (on-time performance), or the time a headway covers,
split at the boundary (expected wait).

4001014 was run by two buses: bus 804 served stops 1 to 20, then bus 814
took over and served 23 to 82. It becomes two performed trips,
`4001014-804` and `4001014-814`, sharing one `trip_id_scheduled`. Scheduled
stops 21 and 22, between one bus's last record and the next one's first,
are `Skipped` visits on the bus that took over, `4001014-814`, so each
scheduled stop has a visit on exactly one bus.

One edit makes the APC-only and GTFS-only cases the sheet needs:
**4001010 is renumbered 4009010.** No GTFS trip has that number, so it is the
APC-only trip (`Added`, its stop visits `Added`). The real 4001010, now with
no APC record, is the GTFS-only trip (`Canceled`, its stop visits `Missing`),
and the only one: every other scheduled trip in the sample's time ran.

`data/raw/timepoints.csv` is the ECR timepoints list for feed
`SamTrans232`, from the flags in a full ECR conversion.

`data/tides/` is the converter's output for the sample: `stop_visits.csv` and
`trips_performed.csv` (TIDES), and `shapes.parquet` and `stops.parquet`
(GeoParquet). The metric tests read these, so they test the metrics on
exactly what the converter produces. In all: 46 performed trips (44
`Scheduled`, 1 `Canceled`, 1 `Added`) and 3,410 stop visits. ECR1188 and
ECR1189 have 21 trips each; ECR1176, ECR1177 and ECR1187 one each, so the
metric tests' representative cases are on ECR1188 and ECR1189.

## Warehouse traffic

The converter's BigQuery queries replay from
`converters/cassettes/convert_apc.yaml` (pytest-vcr), so no test needs
credentials. The matcher includes the SQL text, so a change to the sample or
to a warehouse template means re-recording, then regenerating `data/tides/`:

```bash
glogin
rm tests/converters/cassettes/convert_apc.yaml
uv run --group test pytest tests/converters --vcr-record=once
grep -ci authorization tests/converters/cassettes/convert_apc.yaml   # must be 0
uv run python -m tests.data.generate
```

## Where the tests read the sheet

- **Trips performed, the two counts**: "samtrans data" is the SamTrans
  schedule on the route, as far as the sample covers it: the trips the APC
  recorded and those scheduled wholly within the sample's time. An "apc trip
  id" is one bus's run on a trip number, so 4001014 counts twice: 15 runs
  plus 3 GTFS-only trips is the 18 rows, and the 16 scheduled trips are the
  16 distinct `trip_id_scheduled`.
- **Stops, "Stop ids are all present in the apc data"**: every stop id the
  APC recorded on the route is in `stops`.
- **Shapes, "Stops are within 20m of shape"**: up to 14.5 m in the sample.
- **Corridor speeds, "One entry per trips_performed=scheduled"**: the metric
  has a row per pattern and day part, so this checks that each `Scheduled`
  trip that served both ends of its corridor is one run (`n_travel_times`).
- **Timepoint speeds, "One entry per timepoint pair"**: a pair gets a row per
  day part a bus departed its first stop in. A pair no bus departed has no row
  (on the single-trip patterns, where that bus skipped the stop). ECR1188 and
  ECR1189 have every timepoint pair.
- **Expected wait, "One entry per stop, except the first"**: on patterns run
  by more than one bus, since a headway needs two.
- **Expected wait representative case**: checks `rt_expected_wait_seconds`,
  `scheduled_expected_wait_seconds`, `excess_wait_seconds` and
  `percent_time_excess_wait`.
- **OTP, "One entry per timepoint, except the first"**: on patterns with a
  trip that ran (ECR1187's only trip is canceled).
- **OTP representative case**: there is no average. Deviation is checked as
  `p50_absolute_deviation_seconds` and `p80_absolute_deviation_seconds`, and
  earliness as `proportion_early` (with `proportion_late` and
  `schedule_adherence`).
- **Distances, "distance = shape distance"**: metres along the shape between
  where the two stops project onto it, within 50 m for the corridor and 25 m
  for a segment (`stop_visits.distance` is rounded to whole metres per stop).
