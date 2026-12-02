-- each stop's name and location, from the latest service date it is scheduled on
select stop_id, stop_name, feed_key, pt_geom
from mart_gtfs.fct_daily_scheduled_stops
where service_date in ({{ service_dates | sql_dates }})
    and feed_key in ({{ feed_keys | sql_strings }})
    and stop_id in ({{ stop_ids | sql_strings }})
qualify row_number() over (partition by stop_id order by service_date desc) = 1
order by stop_id
