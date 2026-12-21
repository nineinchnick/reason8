-- A decision may precede the first non-scout army unit. The ordinary general
-- drops those moments because it has no class placement to score yet.
create or replace temp table game_moments as
select getvariable('game')::bigint as match_id, frame - 1 as state_frame, team
from opportunities;

create or replace temp table decisions as
select moment.team, moment.state_frame as frame, false as tick,
    coalesce(list(distinct event.kind order by event.kind)
        filter (event.kind in (select unnest(getvariable('moment_kinds')))), []) as kinds
from game_moments moment
left join events event on event.team = moment.team
    and event.frame > moment.state_frame - getvariable('step_frames')
    and event.frame <= moment.state_frame
group by all;
