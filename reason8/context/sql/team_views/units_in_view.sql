-- The units of every moment's view, one row per moment and unit: every unit of the
-- viewer's ally team that is alive at the moment, finished or not, and the enemy units in
-- its sight or on its radar (`enemies_in_view`). A unit's id and the frame its life began
-- name its life (`lives`).
create or replace temp table units_in_view as
with friendly as (
    select
        moments.match_id,
        moments.frame,
        moments.team as viewer_team,
        if(life.team = moments.team, 'own', 'ally') as side,
        true as in_sight,
        life.unit_id,
        life.from_frame
    from moments
    join lives as life
        on life.match_id = moments.match_id
        and life.ally_team = moments.ally_team
        and life.from_frame <= moments.frame
        and life.until_frame > moments.frame
)

select match_id, frame, viewer_team, side, in_sight, unit_id, from_frame
from friendly
union all
select match_id, frame, viewer_team, side, in_sight, unit_id, from_frame
from enemies_in_view;

drop table if exists enemies_in_view;
