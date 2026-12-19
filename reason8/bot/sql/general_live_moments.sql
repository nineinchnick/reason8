-- The moments the live general decided at (`live_moments`: team, frame, tick)
-- in place of those `05_moments.sql` of `reason8/army/sql/general` makes, for the
-- queries that read the moments after it. Its army and kept moments as there, except
-- that a moment needs no game after it: the inputs do not look ahead.
create or replace temp table candidate_moments as
select live.team, live.frame, live.tick,
    coalesce(list(distinct event.kind order by event.kind)
        filter (where event.kind is not null), []::varchar[]) as kinds
from live_moments as live
left join events as event
    on not live.tick and live.team = event.team and event.frame <= live.frame
    and event.kind in (select unnest(getvariable('moment_kinds')))
    -- a step holds the events of the step before it, as `step_kinds` there, and a moment of
    -- the share network those of its stretch of `debounce_frames`
    and if(
        getvariable('step_frames') > 0,
        event.frame > live.frame - getvariable('step_frames'),
        event.frame // getvariable('debounce_frames') = live.frame // getvariable('debounce_frames')
    )
group by all;

create or replace temp table moment_army as
select moment.team, moment.frame, sum(life.metal) as metal, count(*) as units
from candidate_moments as moment
join general_lives as life
    on life.team = moment.team and life.is_army
    and life.available_frame <= moment.frame and life.until_frame > moment.frame
group by all;

create or replace temp table game_moments as
select getvariable('game')::bigint as match_id, moment.frame as state_frame, moment.team
from candidate_moments as moment
semi join moment_army using (team, frame);
