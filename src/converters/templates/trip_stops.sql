-- every stop each scheduled trip serves, in order, from GTFS stop_times. A trip's
-- stop list is per feed version, so the trip's service date is paired with the
-- version in effect on it
with feed_dates as (
    select * from unnest([
        {%- for entry in feed_dates %}
        struct(date '{{ entry.service_date }}' as service_date, '{{ entry.feed_key }}' as feed_key)
        {{- "," if not loop.last }}
        {%- endfor %}
    ])
),
trips as (
    select trips.service_date, trips.trip_id, trips.feed_key
    from mart_gtfs.fct_scheduled_trips as trips
    inner join feed_dates using (service_date, feed_key)
    where trips.service_date in ({{ service_dates | sql_dates }})
        and trips.trip_id in ({{ trip_ids | sql_strings }})
)
select
    trips.service_date,
    trips.trip_id,
    stop_times.stop_id,
    stop_times.stop_sequence as scheduled_stop_sequence,
    -- seconds from midnight on the service date, running past 24:00 for a
    -- trip that crosses midnight
    stop_times.arrival_sec as scheduled_arrival_sec,
    stop_times.departure_sec as scheduled_departure_sec
from trips
inner join mart_gtfs.dim_stop_times as stop_times
    on stop_times.feed_key = trips.feed_key
    and stop_times.trip_id = trips.trip_id
where stop_times._feed_valid_from in ({{ feed_valid_froms | sql_strings }})
    and stop_times.feed_key in ({{ feed_keys | sql_strings }})
order by service_date, trip_id, scheduled_stop_sequence
