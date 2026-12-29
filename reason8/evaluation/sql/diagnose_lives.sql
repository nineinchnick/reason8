-- Derive finished, half-open standing spans from 00_ownership.sql tables.
-- Ownership includes the destruction frame; standing spans exclude it.
-- Inputs: temp tables `ownership`, `lives`, `teams` (after 00_ownership.sql).
create or replace temp table standing_spans as
select
    o.unit_id,
    o.life,
    o.team,
    t.ally_team,
    t.role,
    o.unit_def,
    l.x,
    l.z,
    greatest(o.from_frame, l.finished_frame) as first_frame,
    least(o.until_frame + 1, l.end_frame) as until_frame
from ownership as o
join lives as l using (unit_id, life)
join teams as t using (team)
where l.finished_frame is not null
  and l.finished_frame <= o.until_frame
  and greatest(o.from_frame, l.finished_frame) < least(o.until_frame + 1, l.end_frame);
