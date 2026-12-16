-- Timepoints for SamTrans route ECR, as (pattern_id, stop_id) for the metrics.
--
-- Source: the ECR public timetable (https://www.samtrans.com/media/23860,
-- effective 11/15/26), which times nine points A-I in each direction:
--
--   A  Palo Alto Transit Center
--   B  Redwood City Transit Center
--   C  El Camino / San Carlos
--   D  El Camino / Hillsdale
--   E  El Camino / 4th (southbound), El Camino / 5th (northbound)
--   F  "Millbrae Transit Center" on the timetable, but the schematic map and the
--      APC schedule both time the bus on El Camino at Linden Ave (northbound)
--      and Victoria Ave (southbound), a short walk from the transit center
--   G  San Bruno BART
--   H  Colma BART
--   I  Daly City BART
--
-- A pattern is a GTFS shape, matching converters.warehouse_gtfs. Each timepoint
-- is a named place with several stops (a bay per direction, a stop on each side
-- of El Camino), so it is resolved to the one stop each shape actually serves.
--
-- `apc_stop_ids` are the bs_ids that carry a real sched_time in the
-- September 2025 APC extract, the stops SamTrans itself timed then. `apc_match`
-- in the output flags any GTFS stop that disagrees with them.
--
-- Run the whole script; the last statement is the result. Save
-- pattern_id,stop_id as CSV for converters.timepoints.read_timepoints (it ignores
-- the review columns). Then check every shape in `check` reads A..I (or a
-- contiguous run, for short turns) with no letter twice.

declare start_date date default date '2025-09-01';
declare end_date date default date '2025-10-31';
declare feed_name string default 'Bay Area 511 SamTrans Schedule';
declare route_name string default 'ECR';

-- the feed versions in effect over the window. dim_stop_times and dim_stops are
-- partitioned by _feed_valid_from: without this filter the stop_times join
-- scans ~550 GB, with it ~3.4 GB
declare feed_valid_froms array<timestamp> default (
    select array_agg(distinct versions._valid_from)
    from mart_gtfs.fct_daily_schedule_feeds as feeds
    inner join mart_gtfs.dim_schedule_feeds as versions
        on versions.key = feeds.feed_key
    where feeds.date between start_date and end_date
        and feeds.gtfs_dataset_name = feed_name
);

create temp table timepoints as
select * from unnest([
    struct('A' as letter, 'Palo Alto Transit Center' as timetable_name,
        r'^Palo Alto Transit (Ctr|Center)' as name_pattern,
        ['347609', '347082'] as apc_stop_ids),
    ('B', 'Redwood City Transit Center',
        r'^Redwood City (Caltrain|Transit)', ['344636', '344633']),
    ('C', 'El Camino / San Carlos',
        r'^El Camino Real & San Carlos Ave', ['343064', '343063']),
    ('D', 'El Camino / Hillsdale',
        r'^El Camino Real & Hillsdale Blvd', ['341152', '341153']),
    -- "E 5th Ave" rather than "5th Ave": Redwood City has its own 5th Ave stop
    ('E', 'El Camino / 4th (SB), 5th (NB)',
        r'^El Camino Real & (E 5th|4th) Ave', ['341145', '341143']),
    ('F', 'Millbrae Transit Center (timed at Linden / Victoria)',
        r'^El Camino Real & (Linden|Victoria) Ave', ['336034', '336627']),
    ('G', 'San Bruno BART', r'^San Bruno BART', ['335628', '335631']),
    ('H', 'Colma BART', r'^Colma BART', ['333511', '333505']),
    ('I', 'Daly City BART', r'^Daly City BART', ['332019', '332014'])
]);

create temp table pattern_stops as
with feeds as (
    select date as service_date, feed_key
    from mart_gtfs.fct_daily_schedule_feeds
    where date between start_date and end_date
        and gtfs_dataset_name = feed_name
),
route_trips as (
    select distinct trips.feed_key, trips.trip_id, trips.shape_id, trips.direction_id
    from mart_gtfs.fct_scheduled_trips as trips
    inner join feeds using (service_date, feed_key)
    where trips.service_date between start_date and end_date
        and trips.route_short_name = route_name
)
select distinct
    route_trips.feed_key,
    route_trips.shape_id,
    route_trips.direction_id,
    stop_times.stop_id,
    stop_times.stop_sequence
from route_trips
inner join mart_gtfs.dim_stop_times as stop_times
    on stop_times.feed_key = route_trips.feed_key
    and stop_times.trip_id = route_trips.trip_id
where stop_times._feed_valid_from in unnest(feed_valid_froms);

create temp table resolved as
select
    pattern_stops.shape_id as pattern_id,
    pattern_stops.stop_id,
    timepoints.letter,
    timepoints.timetable_name,
    stops.stop_name,
    pattern_stops.direction_id,
    pattern_stops.stop_sequence,
    pattern_stops.stop_id in unnest(timepoints.apc_stop_ids) as apc_match,
    pattern_stops.feed_key
from pattern_stops
inner join mart_gtfs.dim_stops as stops
    on stops.feed_key = pattern_stops.feed_key
    and stops.stop_id = pattern_stops.stop_id
inner join timepoints
    on regexp_contains(stops.stop_name, timepoints.name_pattern)
where stops._feed_valid_from in unnest(feed_valid_froms)
-- a shape can serve more than one stop matching a timepoint's name: northbound
-- shapes pass both Linden Ave (timed) and Victoria Ave (not timed that way).
-- Then only the stop the APC times counts
qualify pattern_stops.stop_id in unnest(timepoints.apc_stop_ids)
    or count(distinct pattern_stops.stop_id)
        over (partition by pattern_stops.shape_id, timepoints.letter) = 1;

-- review: one row per shape, its timepoints in running order. A full trip reads
-- ABCDEFGHI or IHGFEDCBA; anything with a repeated letter or apc_mismatches > 0
-- needs a look before the CSV is used
select
    pattern_id,
    any_value(direction_id) as direction_id,
    string_agg(letter, '' order by stop_sequence) as letters_in_order,
    countif(not apc_match) as apc_mismatches,
    count(distinct feed_key) as n_feeds
from resolved
group by pattern_id
order by pattern_id;

-- result: the timepoints file, with review columns alongside
select distinct
    pattern_id,
    stop_id,
    letter,
    timetable_name,
    stop_name,
    direction_id,
    apc_match
from resolved
order by pattern_id, direction_id, letter;
