-- each scheduled trip's GTFS trip_id, pattern (its GTFS shape), route and
-- direction, on the feed version in effect on its service date. A source knows
-- the trip by its trip_short_name (the APC trip number), so that is the lookup
{%- if whole_routes %}.
-- With whole_routes, every trip on each route and date that has one of the
-- trip numbers comes back, so the scheduled trips the source has no record of
-- can be added as canceled. A window over the same scan finds the routes, so
-- this reads no more than the trip-number lookup does
{%- endif %}
select
    trips.service_date,
    trips.trip_short_name,
    trips.trip_id,
    trips.shape_id as pattern_id,
    trips.route_id,
    trips.direction_id,
    trips.feed_key
from mart_gtfs.fct_scheduled_trips as trips
where trips.service_date in ({{ service_dates | sql_dates }})
    and trips.feed_key in ({{ feed_keys | sql_strings }})
{%- if whole_routes %}
qualify logical_or(trips.trip_short_name in ({{ trip_short_names | sql_strings }}))
    over (partition by trips.service_date, trips.route_id)
{%- else %}
    and trips.trip_short_name in ({{ trip_short_names | sql_strings }})
{%- endif %}
order by service_date, trip_short_name
