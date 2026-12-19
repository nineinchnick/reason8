-- Adjacent owners share history unless the engine created another unit
-- in the very frame it destroyed the old one.
with segments as (
    select unit_id, from_frame,
           lag(until_frame) over (partition by unit_id order by from_frame) as previous_end
    from units
)
select max(case when previous_end is distinct from from_frame or created.frame is not null
                then from_frame end)
       over (partition by segments.unit_id order by from_frame) as birth
from segments
left join (select distinct unit_id, frame from events where kind = 'created') created
    on created.unit_id = segments.unit_id and created.frame = segments.from_frame
order by segments.unit_id, from_frame
