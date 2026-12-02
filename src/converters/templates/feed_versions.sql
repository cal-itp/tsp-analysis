-- the schedule feed version in effect on each service date. The feed can change
-- part way through a window, and its _valid_from is what partitions the
-- feed-versioned tables (dim_stop_times), so later queries take these as
-- literals to keep their scans pruned
select
    feeds.date as service_date,
    feeds.feed_key,
    versions._valid_from as feed_valid_from
from mart_gtfs.fct_daily_schedule_feeds as feeds
inner join mart_gtfs.dim_schedule_feeds as versions
    on versions.key = feeds.feed_key
where feeds.date in ({{ service_dates | sql_dates }})
    and feeds.gtfs_dataset_name = '{{ feed_name }}'
order by service_date
