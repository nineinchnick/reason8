-- Deltas continue across transfers. Expand each unit's changes once, including
-- previous owners, before assigning the snapshots to the player's units.
select q.* from queue_changes q
where q.unit_id in (select unit_id from present where side='own')
    and q.frame<=last_tick()
order by q.unit_id,q.frame;
