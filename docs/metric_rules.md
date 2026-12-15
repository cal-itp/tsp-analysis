# Metric rules

> **History.** This document was the README of the original test suite,
> removed after commit `0336e55`. The fixtures (`fixtures/...`), cassettes and
> test files it names are in that commit (`git show 0336e55:tests/...`). They
> are kept here as the evidence for each rule. The current tests run on one
> shared sample instead: see `tests/README.md`.

The metrics read TIDES `stop_visits` and `trips_performed`, as the converters
write them. Each fixture under `fixtures/<scenario>/` is a pair of CSVs holding
a few whole performed trips: every stop visit, and the trips' rows.

## Where the fixtures come from

Rows are copied verbatim from the converter's ECR output,
`runbooks/convert_apc.py --route 400` over the whole Sep–Oct 2025 extract, with
the ECR timepoints file. That output has GTFS scheduled arrival and departure
times at every stop. Three fixtures are edited, and are marked below.

Every trip is `In service`. Each scenario's trips are on one pattern, and none
is on the partial service dates at the edges of the extract (8/31, 10/31).
Except in `multi_vehicle`, every trip runs the whole route from the pattern's
first stop. A full ECR trip has 80 pattern stops, so each trip is about 80 rows.
Of those, 9 are timepoints, and a third or more are `Skipped`: the bus passed
the stop without opening its doors.

| scenario | trips | what it pins down |
| --- | --- | --- |
| `basic` | ECR1188 on Sun 9/7: 4007017, 4007019, 4007021, 4007023, 4007025, scheduled from 07:55 to 10:54 | the plain case. One bus each, every timepoint served, no bus passing another anywhere |
| `skipped_stops` | ECR1188 on Sun 9/7: 4007025, 4007027, 4007029 | 4007027 skipped the timepoint at stop 341143 (sequence 45, due 10:13), which both its neighbours served. Its travel time into that timepoint and out of it is undefined, and its headway pairs at that stop are broken, not bridged |
| `two_service_dates` | ECR1188 on Wed 9/10 and Thu 9/11: 4001017, 4001019, 4001021 on each date, 06:10 to 08:44 | trip ids repeat daily. Six trips, not three; service dates are pooled; no headway pairs across dates |
| `past_midnight` | ECR1188, service date Sun 9/7: 4007123 (23:30 to 01:15), 4007125 and 4007127 (00:10 to 02:24, all scheduled on 9/8 by the clock) | a service date's late trips run on the next calendar day; the service date stays 9/7. 4007123 reached stop 21 at 23:51:48, due 00:01: its arrival is Owl to on-time performance (scheduled clock), and the gap it opens starts in Evening to expected wait (actual clock). These overnight runs skip most stops (57 to 67 of 80), including 2 or 3 timepoints each |
| `overtaking` | ECR1188 on Mon 9/8: 4001087, 4001089, 4001091, scheduled 14:40 to 17:35 | 4001091 passes 4001089 partway along the route and arrives ahead of it at 11 stops, from pattern stop 61 (about 16:54) to the end. Headways pair buses in the order they actually arrived, so none is negative |
| `multi_vehicle` | SamTrans232:ECR1189 on Tue 9/2: 4001012 (pattern stops 15–79), then 4001014 run by bus 804 (stops 1–20) and bus 814 (23–82) | one scheduled trip, two performed trips (`4001014-804`, `4001014-814`) sharing a `trip_id_scheduled`. Each is a trip in its own right |
| `thresholds` | **edited.** ECR1188 on Mon 9/8: 4001051, 4001053, 4001055, 4001061, 4001063, 4001065, 4001069, 4001071, every timepoint scheduled 10:10 to 14:58 (Midday) | inclusive punctuality thresholds; per-stop vs pooled percentiles (see below) |
| `arrival_not_departure` | ECR1188 on Sun 9/7: 4007003 (06:00), 4007033 (09:55) | on-time performance reads arrival, and ignores the first timepoint (see below) |
| `single_gap` | ECR1188 on Sun 9/7: 4007003 (06:00), 4007005 (06:20) | two trips, so each stop and day part holds at most one headway, which has no variance |
| `late_departure` | ECR1188 on Thu 9/11: 4001041, 4001043, 4001045 | 4001043 was due to leave stop 30 at 09:57 (AM Peak) and left at 10:00:04 (Midday), 184 s late, then served stop 45. Its travel time into 45 counts in Midday, where it ran; by the schedule it would be AM Peak. 4001045 skipped stop 53, away from that segment |
| `negative_travel_time` | **edited.** `basic`'s rows, with one arrival moved | a travel time below zero is dropped (see below) |
| `canceled_trip` | **edited.** `basic`'s rows, with 4007021 canceled | a trip that did not run: its scheduled headways count, measured gaps run across it, and it is in no travel time or on-time count (see below) |

In `arrival_not_departure`, deviations at each timepoint, by arrival and by
departure (seconds, actual less scheduled):

| pattern stop | 1 | 8 | 21 | 30 | 45 | 53 | 61 | 68 | 80 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4007003 arrival | −255 | −18 | −154 | −174 | −287 | −113 | −81 | −205 | −198 |
| 4007003 departure | −11 | −1 | −13 | −17 | −16 | −13 | −72 | −26 | −93 |
| 4007033 arrival | −201 | 58 | 135 | 73 | 176 | 199 | 295 | 313 | 196 |
| 4007033 departure | 19 | 58 | 168 | 83 | 189 | 217 | 317 | 370 | 1749 |

- Stop 1 is the first timepoint. Both buses arrived minutes early, at the end of
  their layover, and left on time. It is ignored.
- 4007003 was held at its timepoints: early by arrival at 7 of the other 8,
  early by departure at 2 (61 and 80).
- 4007033 at stop 61 is on time by arrival (295 s) and late by departure
  (317 s). At stop 80, the end of the line, it arrived on time and stood for
  half an hour: 1749 s late by departure.

### The edited fixtures

Everything not listed here is as the converter wrote it.

- **`thresholds`.** Real ECR data has arrivals exactly 60 and 61 s early and
  300 and 301 s late at timepoints, scattered across stops and days. To get
  all four, plus on-time arrivals, at every timepoint of one small fixture, each
  of the 8 trips (whole runs, every timepoint served, one bus) has its arrival
  at every timepoint but the first set to exactly its scheduled arrival plus:

  | trip | 4001051 | 4001053 | 4001055 | 4001061 | 4001063 | 4001065 | 4001069 | 4001071 |
  | --- | --- | --- | --- | --- | --- | --- | --- | --- |
  | deviation (s) | −60 | −61 | +300 | +301 | 0 | 0 | 0 | 0 |

  The departure at each of those timepoints moves by the same amount, so the
  dwell is the real one. The first timepoint and stops that are not timepoints
  are as recorded; at the first timepoint, 4 of the 8 arrived 60 s or more
  early, so counting it would change the result. This is the subtask's
  `punctuality_thresholds` on real trips, so its expected values hold: at each
  of the 8 timepoints after the first, 2/8 early, 2/8 late, p50 |deviation|
  30 s, p80 204.4 s; pooled over the 64 timepoint arrivals, p50 30 s, p80
  300 s. Every one is scheduled between 10:10 and 14:58 (Midday). Use it for
  on-time performance only: 4001063 arrives ahead of 4001061 at three stops.

- **`canceled_trip`.** Trip 4007021 is made a canceled trip as the converter
  writes one (see `docs/converter_rules.md`, "Trips with no record"): in
  `trips_performed`, `schedule_relationship` `Canceled` and `vehicle_id`
  `canceled`; each of its 80 stop visits `Missing`, with its actual times
  cleared. Its scheduled times, sequences and timepoint flags are as recorded.
  It was converted before cancellations were, so it is `basic`'s trip; a real
  canceled trip from a re-run conversion can replace it.

- **`negative_travel_time`.** Trip 4007019's `actual_arrival_time` at its
  second timepoint (stop 333505) is moved from 08:20:07 to 08:09:34, 20 s
  before it left its first timepoint. Real ECR data has no negative travel time
  between timepoints. The converter orders a trip's visits by door open, so
  only a source that disagrees with itself could produce one.

### Distance

The fixtures were converted before the converter filled `distance`, so they
have no such column. Speed tests add one with `conftest.with_distance`: round
mileposts at ECR1188's timepoints (`ECR1188_MILEPOSTS`, 0 to 15 mi; stops
between interpolated), rounded to whole metres and filled as
`warehouse_gtfs.attach_distances` fills them (see `docs/converter_rules.md`,
"Distance"). That keeps the arithmetic by hand. Every speed it gives is under
30 mph; `STOP_8_AT_10_MILES` moves stop 8 out to 10 mi to make two of
`basic`'s runs impossibly fast.

## Rules the tests pin down

- A trip is `(service_date, trip_id_performed)`; a pattern is `pattern_id`; a
  stop on it is `scheduled_stop_sequence`.
- A timepoint is a visit with `timepoint` true.
- Only `In service` trips count, in every metric.
- **Travel time** is reported per segment, from one timepoint on the pattern
  to the next, at the timepoint it ends at: the trip's actual arrival there
  less its actual departure from the timepoint before. It is measured only if
  the trip served both ends, is never bridged back to an earlier timepoint,
  and is dropped if negative. `n_travel_times` counts the travel times
  measured. A segment and day part that some trip ran (a visit, served or
  skipped, at both ends) keeps its row even if nothing was measured, with
  `n_travel_times` 0 and NaN percentiles.
- **Travel time's day part is the clock hour of the bus's actual departure
  from the segment's first timepoint.** The metric measures the conditions a
  run met, so a bus leaving late counts in the later day part, whose traffic
  it ran in. The whole travel time goes there, even if the bus arrives in the
  next day part: it is one observation of one bus, so it is not split as a
  headway is. A trip that skipped the segment's first timepoint has no
  departure to place it by and is not on the segment; one that served it and
  skipped the second is placed by its departure but yields no travel time.
  The pattern's first timepoint ends no segment, so it has no row.
- **Stop to stop** (`between="stops"`) treats every pattern stop as a
  timepoint: a segment runs from one stop to the next, with the same rules.
  The SamTrans data skips many stops, and a skip at either end leaves a trip's
  travel time unmeasured (it is never bridged to the stop before), so
  stop-to-stop segments have far fewer travel times than timepoint ones.
- **A detour off the pattern voids the segment.** A trip that served a stop
  off its pattern (null `scheduled_stop_sequence`) between a segment's two
  visits, by `trip_stop_sequence`, did not run the segment as the pattern
  has it: its travel time and speed there are dropped. Before the first
  timepoint or after the last, it is in no segment.
- **Median travel time.** `p50_travel_time_seconds` is reported beside the
  two percentiles, whatever they are.
- **Speed** is a trip's distance over its travel time, in mph. Its distance
  over a segment is the sum of `distance` (metres along the shape from the
  previous served stop) over its served visits after the segment's first, up
  to and including its last, and is null if any is. The table reports
  `p50_speed_mph` and the slow end, the percentile at one minus the upper
  travel-time percentile (`p20_speed_mph` by default), over the trips'
  speeds: close to, but not exactly, distance over the p80 travel time.
  `distance_miles` is the median trip's distance.
- **A speed over `max_speed_mph` (60 by default) is an error.** No bus
  covers that much of El Camino that fast, so the times or the distance are
  wrong: the speed and the travel time are both dropped, as a negative travel
  time is. Exactly the limit is kept. A zero travel time is an infinite speed,
  so it is an error too. A trip with no distance on a segment cannot be
  checked: its travel time counts and it has no speed. With no `distance`
  column, there are no speeds and the travel times are as before.
- **Speed errors per trip** (`count_speed_errors`): one row per trip that ran,
  with the segments whose speed could be checked (`n_speeds`), those over the
  limit, and the proportion. It counts exactly the speeds the variability
  table checked.
- **Corridor** (`calculate_corridor_speed`): a pattern's first timepoint to
  its last, one run per trip that served both. A skip at either end leaves
  the run out (there is no departure or arrival to bound it); skips in
  between are ignored, and a detour off the pattern in between leaves it out.
  Canceled, partial (each bus of a multi-bus trip) and non-`In service` trips
  ran no corridor. The run goes whole to the day part, or with
  `group_by="hour"` the clock hour (0-23), of its departure from the first
  timepoint. Travel time percentiles, variability, speeds and errors are as
  for segments. A pattern and group some bus left the first timepoint in
  keeps its row even if no run was measured.
- **Arrival, not departure.** Headways and on-time performance read
  `actual_arrival_time` against `schedule_arrival_time`. A bus can be held at
  a timepoint, or stand at the end of the line, so its departure says little
  about when it reached the stop.
- **No metric reports at the pattern's first stop.** Arrival there is the end
  of the bus's layover: when a bus reaches the start of the line depends on
  its recovery time and on how late its previous trip ran, not on how the
  route is running. No metric has a row for it: travel time has no
  segment ending there, and headways and on-time performance leave it out.
  It is the pattern's first stop that is left out, not each trip's: bus 814
  in `multi_vehicle` joins at stop 23, and its arrival there counts.
- **Headways** run arrival to arrival, within a service date, pattern and
  stop. Visits there are taken in scheduled-arrival order, and every two in a
  row make a scheduled headway. It is measured only if both were served: a
  `Skipped` visit means nobody boarded or alighted, not that no bus came, so a
  gap across it is unknown and is not bridged. Within a run of served visits,
  actual arrivals pair in the order the buses came and scheduled ones in
  scheduled order, so a bus passing another never makes a negative headway.
- **A gap is split across day parts by the time it covers.** Expected wait is
  the average remaining wait of a rider arriving at a random moment in the
  day part: a gap [a, b) contributes ((b − s)² − (b − e)²) / 2 of waiting over
  its slice [s, e), and the expected wait is total waiting over total time
  covered. A gap wholly inside a day part gives Σ H² / (2 Σ H), and a single
  gap gives half of it (not NaN, as in the subtask). Scheduled gaps are split
  the same way by scheduled time. `percent_time_excess_wait` is the share of
  covered time in the first `max(H − S, 0)` seconds of each gap.
  `n_headways` and `n_scheduled_headways` count gaps with a slice in the day
  part, so a gap crossing a boundary counts in both.
- **Or a gap goes whole to the day part it opens in** (`gap_day_part="start"`,
  the subtask's rule). The day part is the clock hour of the gap's first
  arrival, actual for measured gaps and scheduled for scheduled ones, and the
  whole gap counts there: Σ H² / (2 Σ H) over the gaps opening in the day
  part. Each gap is counted once. A gap inside one day part gives the same
  result under both rules. The subtask placed a gap by the first bus's
  departure; this keeps arrival, as every headway here does.
- **A trip that did not run is in the schedule but not on the street.** Its
  visits are `Missing` (the converter's canceled trips: a scheduled trip the
  APC has no record of). Its scheduled headways count, so the scheduled wait
  is the published one. No bus came, so a measured gap runs across it, from
  the bus before to the bus after, and is held against the scheduled headway
  after the bus before: a 30-minute gap where 15 was promised has 15 minutes
  over. Unlike a skip (the bus came and did not stop, so the gap is unknown),
  it does not break a run. Travel time and on-time performance leave it out:
  it ran no segment and was due nowhere.
- **A stop and day part with scheduled headways but none measured still has a
  row**, with `n_headways` 0 and NaN for everything measured.
- **A report for one day part filters the rows.** Each gap is assigned to the
  day parts it covers before anything is summed. Filtering the stop visits to
  a time window first would lose the gaps reaching across its edges.
- **On-time performance** compares actual to scheduled arrival at every
  timepoint after the first. Early is 60 s or more ahead of schedule and late
  is 300 s or more behind; both thresholds are inclusive. Day part comes from
  the scheduled arrival. A skipped timepoint has no arrival, so it is neither on
  time nor off it: it counts in `n_scheduled_visits`, not in
  `n_timepoint_arrivals`, and the percentiles and proportions are over the
  arrivals alone. A stop or day part whose visits were all skipped keeps its
  row, with `n_timepoint_arrivals` 0 and NaN for everything measured.
- **On-time performance's pooled table weighs every timepoint evenly.** Each
  arrival is weighted by one over the arrivals at its timepoint in that day
  part, so a pooled proportion is the average of the per-stop proportions. The
  SamTrans data skips so many stops that weighting by arrival would let the
  well-served timepoints decide the result. Pooled percentiles use the same
  weights: sorted, value k sits at position (S_k − w_k) / (S_n − w_n), with S
  the running weight, which is the plain linear percentile when weights are
  equal. The counts stay plain counts.

## Day parts

Every metric reports by day part (Owl 0–4, Early AM 4–7, AM Peak 7–10, Midday
10–15, PM Peak 15–20, Evening 20–24, by the clock), but each takes the day part
from a different time, chosen for what it measures:

| metric | day part from | split across a boundary | why |
| --- | --- | --- | --- |
| travel time | actual departure from the segment's first timepoint | no: the whole travel time goes to one day part | it measures the conditions a run met, which are those of when it really ran; a run is one observation of one bus, so it is not split |
| corridor travel time and speed | actual departure from the pattern's first timepoint (or its clock hour) | no: the whole run goes to one group | as for segments: one run of one bus, in the traffic it left into |
| expected wait | actual arrivals (scheduled gaps: scheduled arrivals) | yes, by the time each gap covers (or, with `gap_day_part="start"`, no: the whole gap goes to the day part it opens in) | it measures riders' time, which passes on the real clock |
| on-time performance | scheduled arrival at the timepoint | no | a bus is judged in the day part it was due in |

Travel time and expected wait follow what actually ran, because they measure
conditions within the day part. On-time performance follows the schedule,
because it measures the bus against the plan. So the same stop and day part in
two tables need not describe the same buses.
A table joining the metrics by day part mixes these clocks.

The tests are `test_travel_time_metrics.py`, `test_expected_wait.py` and
`test_on_time_performance.py`, ported from the subtask's, plus
`test_corridor_speed.py` and `test_speed_errors.py`. Each metric takes the
`TidesTables` pair; `conftest.py` loads a scenario as one.

## Regenerating

The fixtures were extracted by a throwaway script, which is not committed. The
tables above are enough to pull the same trips out of a fresh converter run.
