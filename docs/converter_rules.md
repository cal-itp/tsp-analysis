# Converter rules

> **History.** This document was the README of the original test suite,
> removed after commit `0336e55`. The fixtures (`fixtures/...`), cassettes and
> test files it names are in that commit (`git show 0336e55:tests/...`). They
> are kept here as the evidence for each rule. The current tests run on one
> shared sample instead: see `tests/README.md`.

Converters produce two TIDES tables, `stop_visits` and `trips_performed`. Their
columns, types, required fields, keys and enumerations come from the spec files
vendored in `src/converters/tides_spec/`. `test_schema.py` checks the contract
itself.

## APC fixtures (`fixtures/apc/`)

Each fixture is a few rows copied verbatim from
`apc/SamTrans APC September October 2025 Separate/September_APC.csv`, picked
for one quirk of the export:

| file | rows | quirk |
| --- | --- | --- |
| `basic.csv` | trip 4001100, stops 2–4, 2025-09-02 | a timed stop (Palo Alto Transit Ctr), and two untimed stops whose `sched_time` is just the APC timestamp |
| `overnight.csv` | trips 2927061, 4007126 | `transit_date_time` on 8/31 for visits on 9/1's clock; scheduled 23:58 (stays on 8/31) and 00:04 (rolls to 9/1) |
| `non_revenue.csv` | route 0 trip; `bs_id` 0 before a revenue trip's first stop; `ext_trip_id` 0 | the three kinds of record that are not revenue stop visits |
| `duplicates.csv` | trip 1217005 seq 2 ×3; trip 1171008 at one stop ×2, with trip 1171001's final stop | three records sharing one `actual_sequence`; a final stop copied onto the bus's next trip, which really started there 2 hours later |
| `turnaround.csv` | route 120, bus 1006, trips 1201022 then 1201027 | one door event ending one trip and starting the next |
| `multi_vehicle.csv` | trip 1227042 on vehicles 854 and 527 | one scheduled trip run by two vehicles |
| `trip_id_reused.csv` | trip 4001002 on 9/2 (bus 463) and 9/3 (bus 531) | the same trip id on two dates, one bus each day |
| `back_to_back.csv` | bus 910, trips 4001114 then 1241057, 9/4 | a trip ending and the next starting at the same stop (Daly City BART bay 3) |
| `bunched.csv` | trips 4001029 and 4001031 at two shared stops, 9/2 | two buses running together, records alternating in the file |
| `split_month_sep.csv`, `split_month_oct.csv` | trip 2921095, service date 9/30 | one trip split across the monthly files at midnight |
| `midnight_tail.csv` (from `October_APC.csv`) | trip 4001142: bus 453 on 10/2 (2 stops), its 2 route-0 records after midnight filed under 10/3, bus 471 on 10/3 (2 stops) | an evening trip's headsign cleared after midnight: its tail moves to the next service date as route 0, no stop. It is an APC artifact, not a trip or a second bus |
| `stray_record.csv` | trip 4001142 on 9/16: bus 436, one route 400 record with no stop at 00:41; bus 444's run that night (2 stops) | a record on the route but at no stop: an artifact, not a trip or a second bus |
| `full_trip.csv` | every record of trip 4001004 on 9/2, bus 458: Palo Alto Transit Ctr (04:36) to Daly City BART (06:02), pattern ECR1189, 28 stops served and one no-stop record | a whole pattern run end to end. Its distances must sum to the warehouse shape's length (`TestDistanceMatchesShapeLength`). Kept out of `SCHEDULE_SAMPLE` so that test's SQL, and cassette, stay as they were |

Rules these fixtures pin down, from what the full September extract shows:

- **Scheduled time.** `sched_time` has a meaningless date part, often the
  schedule build date (e.g. 2025-07-16), so only its clock time is used. 72% of
  in-service records have `sched_time == apc_date_time`. That means the stop is
  untimed (null `schedule_arrival_time`), not that the bus was exactly on time.
  This is only the converter's first pass: `warehouse_gtfs.attach_pattern_stops`
  then replaces the scheduled arrival with GTFS's, and adds the scheduled
  departure, on every visit it places on a pattern stop (see below).
  `TestGtfsScheduleAgreesWithApc` checks, against the real warehouse, that the
  two agree to the minute wherever the APC had a timed stop.
- **Sequence.** `actual_sequence` does not always advance: 715 trip/sequence
  keys cover more than one stop. `trip_stop_sequence` is renumbered per
  performed trip by actual arrival.
- **Repeated stop.** Where a performed trip has consecutive records at the same
  stop (ignoring no-stop records between them), the latest is kept. In
  September these are the APC filing a trip's final stop under the bus's next
  trip as well, when the bus left and came back later to start that trip (60
  cases, e.g. 1171008).
- **Turnarounds.** 15,088 door events in September are filed under two trips
  on the same bus: the last stop of one and the first stop of the next, the bus
  arriving as one trip and leaving as the other. The ending trip keeps both
  times. The starting trip gets a null `actual_arrival_time`, since the bus
  did not arrive as that trip. Recognising one needs both trips in the input.
- **Passed stops.** The APC records only stops where the doors opened. A full
  northbound ECR trip serves 12 to 74 of its stops (median 49), and even
  mid-route timepoints have no record on about 1 trip in 5. Against the
  scheduled trip's GTFS `stop_times`, `warehouse_gtfs.attach_pattern_stops`:
  - sets `scheduled_stop_sequence` on every served visit
  - sets `schedule_arrival_time` and `schedule_departure_time` from GTFS on
    every visit placed on a pattern stop, served or skipped. GTFS counts from
    midnight on the service date past 24:00, so a 24:15 stop time is 00:15 on
    the next day. A served stop off the pattern keeps the APC's scheduled
    arrival and has no scheduled departure
  - adds a `Skipped` visit, with no actual times, for each pattern stop that
    has no record: between the trip's first and last served stops, and also
    before the first and after the last
  - renumbers `trip_stop_sequence` over served and skipped visits together

  Stops before the first or after the last record are skipped too. SamTrans
  does not run partial trips, so a trip first recorded part way along (124 of
  3,317 `ECR1189` trips start after stop 2) most likely had its APC off at the
  start, not a bus that joined the route late. This keeps the two TIDES values
  apart: `Skipped` is a trip that ran with no record at a stop, and `Missing`
  is a trip with no record at all (see "Trips with no record"). A scheduled
  trip run by several buses gets its leading stops on the bus that served its
  first stop and its trailing ones on the bus that served its last; the stops
  between one bus's last record and the next one's first go to the next bus
  as skipped, so every scheduled stop has a visit on exactly one bus. A served stop that is not in `stop_times`
  keeps its time order with a null `scheduled_stop_sequence`. In a loop,
  repeat visits to a stop match its occurrences in order.
- **Trips with no record.** About 1 in 20 scheduled ECR trips has no APC record
  at all on its date: a 30-minute gap in a 15-minute schedule, with no other
  pattern's trip and no dropped artifact inside it. The converter takes these
  as not run (there is no GTFS-RT here to say otherwise).
  `warehouse_gtfs.get_trip_patterns(whole_routes=True)` returns every
  scheduled trip on the routes and dates of the APC's trips, in the same query
  and scan as the plain trip-number lookup (a window over the scan, not a
  second query). `attach_canceled_trips` then adds each trip whose number the
  APC lacks on its date, if it is scheduled wholly within the APC's earliest
  and latest actual times (so the partial edge dates do not invent
  cancellations), as TIDES has it:
  - `trips_performed`: `schedule_relationship` `Canceled`, `trip_type`
    `In service`, the GTFS `trip_id_scheduled` and pattern.
    `trip_id_performed` is the trip number. `vehicle_id` is required, and the
    spec does not say what a trip that never ran should carry, so it is the
    placeholder `canceled`
  - `stop_visits`: one per scheduled stop, `schedule_relationship` `Missing`,
    GTFS scheduled times, no actual times, `trip_stop_sequence` 1..n
- **Trips the schedule lacks.** The reverse case: an in-service APC trip whose
  trip number has no GTFS trip on its service date. `attach_patterns` leaves
  its `trip_id_scheduled` and pattern null and sets its
  `schedule_relationship` to `Added`, so `Scheduled` means a trip matched to
  the schedule. Deadhead trips are left as they were.
- **Several vehicles on one trip** (about 1,000 trip/dates). Each vehicle is its
  own performed trip, `<ext_trip_id>-<vehicle_id>`. All of them get the same
  `trip_id_scheduled`.
- **Trip ids.** `ext_trip_id` is the GTFS `trip_short_name`, not the GTFS
  `trip_id` (`14120203-151-Blocks-Weekday-60`). `trip_id_performed` keeps the APC
  trip number. `trip_id_scheduled` is the GTFS `trip_id`: the converter leaves
  it null, and `warehouse_gtfs.attach_patterns` fills it by matching
  `trip_short_name`.
- **Monthly files.** The extracts are split by the record's clock date, not
  service date. 40 trips on 9/30 continue into the October file, so all months
  are converted in one call. The edges of the extract are partial: service date
  8/31 lacks its pre-midnight records (415 records present), and trips on
  10/31 that run past midnight are cut off. The converter keeps these; the
  metrics leave partial service dates out (see `metrics.coverage`).
- **APC artifacts.** A bus's records under a trip number on a service date
  with none on a route (`current_route_id` ≠ 0) at a stop (`bs_id` ≠ 0) are not
  a trip: they are after-midnight tails, stray sign-ons, or pings. They are
  dropped before buses are counted, so they never make `<trip>-<bus>` either,
  and `convert_with_report` lists them (the runbook writes `dropped_trips.csv`).
  So every performed trip is `In service`. Within a trip, records with no stop
  are not stop visits. Records with `ext_trip_id` 0 (32k) belong to no trip and
  are dropped.
- **Route filter.** A route is kept by `current_route_id` (the headsign route),
  record by record, before trips are built. At every record placed at a stop
  it agrees with the route read off the trip number (3 exceptions in 1.5M, all
  route 0). Where they differ the headsign is cleared: on ECR, 163 records
  under ECR trip numbers, mostly after-midnight tails and stray sign-ons. ECR
  Sep–Oct then drops 6 more artifacts, records on route 400 at no stop: five
  of 1–2 records, and `10013740` on 9/11, 48 records over 1 h 40 min with 93
  boardings, which looks like a real run under a bad trip number that the APC
  never placed at a stop.

- **Distance.** TIDES `stop_visits.distance` is the distance, in metres,
  from the previous stop the bus served, measured **along the pattern's
  shape** between the two stops' warehouse locations.
  `warehouse_gtfs.attach_distances`, in California Albers metres (EPSG:3310)
  and with the shape of the trip's own feed version, places each served
  visit's stop on the shape by plain projection (`utils.geometry.places_along`,
  shared with `utils.maps.line_segments`; it does not handle loops and warns
  when stops project out of order), and takes
  the gap from the previous served stop's place, rounded to whole metres. It
  leaves null: a trip's first served visit, `Skipped` and `Missing` visits
  (the next served visit measures across them), trips with no pattern, and
  both gaps touching a served stop off the pattern (a detour no distance
  along the shape describes) or a stop the warehouse has no location for.

  Along the shape, because straight lines between stops come out 6-7% short
  of it even through every GTFS stop (0.94 of ECR1188's 44.3 km), as they cut
  every curve. Stop locations, not the APC's `veh_lat`/`veh_long`, because on
  the Sep-Oct ECR extract the bus's position changes nothing that matters: it
  sits a median 6.5 m along the line from its pole (99th percentile 66 m), so
  timepoint segment distances move a median 0.18% (99th percentile 1.9%),
  per-segment p50 and p20 speeds under 1.1%, and the same one run is over
  60 mph either way. On 500 m stop-to-stop segments it adds a few percent of
  GPS scatter, not accuracy, and using it would mean carrying positions
  beside the tables and rules for bad ones (0.15% of records are over 100 m
  from their stop, a few kilometres off).

## Warehouse cassettes (`cassettes/`)

`test_warehouse_gtfs.py` runs the real converter against BigQuery once and
replays the recorded HTTP traffic afterwards (pytest-vcr). No credentials are
needed to replay: the client is anonymous whenever its cassette exists.

The current suite records and replays the same way, from one cassette; to
record it, see `tests/README.md`, "Warehouse traffic".

The matcher compares requests on method, path, query string and the SQL text,
ignoring the random `requestId` in query bodies. If you change a converter's SQL,
its cassettes stop matching and must be re-recorded.
