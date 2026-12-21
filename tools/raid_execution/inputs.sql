-- The grouped army order in view_army can fold later updates into its first
-- packet. Only use positions and health from that view, and actual queues.
select a.frame + 1 as frame, concat(a.unit_id, '@', u.from_frame) as member,
       a.class, a.x, a.z, a.health, q.queue
from view_army a
join units u using (unit_order)
asof left join queues q
    on a.unit_id = q.unit_id and u.finished_frame = q.finished_frame
    and a.frame >= q.frame
order by frame, a.unit_id;
