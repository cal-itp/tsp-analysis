-- each pattern's geometry as an array of WKT points. A shape does not change
-- within a feed version, so one row per shape and feed
select shape_id as pattern_id, feed_key, any_value(pt_array) as pt_array
from mart_gtfs.fct_daily_scheduled_shapes
where service_date in ({{ service_dates | sql_dates }})
    and feed_key in ({{ feed_keys | sql_strings }})
    and shape_id in ({{ pattern_ids | sql_strings }})
group by pattern_id, feed_key
order by pattern_id, feed_key
