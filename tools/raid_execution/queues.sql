-- The exporter carries the queue across transfers. Keep every owner's changes
-- for these IDs. Completion identifies the same finished unit across owners.
select q.*, u.finished_frame
from raw_queues q
join units u using (unit_id, team)
semi join view_army a on a.unit_id = q.unit_id
where q.frame >= u.from_frame and (u.until_frame is null or q.frame < u.until_frame)
    and q.frame < getvariable('last_frame')
order by q.unit_id, q.frame;
