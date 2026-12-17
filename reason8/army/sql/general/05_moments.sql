-- The moments the general decides at: every `tick_frames` while the player has army,
-- and when an event of `moment_kinds` happens. Events in the same `debounce_frames`
-- make one moment at the first frame, with only the kinds known then. A tick
-- suppresses triggers in its stretch. With `step_frames` above zero the player
-- decides every `step_frames` instead, each moment with the kinds of the events of
-- its step. A moment needs `horizon_frames` of game after it.
-- Callers that set no `step_frames` (the checks of the bot's inputs) get the ticks.
set variable step_frames = coalesce(getvariable('step_frames'), 0);

create or replace temp table candidate_moments as
with ticks as (
    select team, unnest(generate_series(
        getvariable('tick_frames'), getvariable('last_frame'), getvariable('tick_frames')
    ))::integer as frame
    from teams
    where getvariable('step_frames') = 0
),
steps as (
    select team, unnest(generate_series(
        getvariable('step_frames'), getvariable('last_frame'), greatest(getvariable('step_frames'), 1)
    ))::integer as frame
    from teams
    where getvariable('step_frames') > 0
),
step_kinds as (
    select step.team, step.frame,
        coalesce(list(distinct event.kind order by event.kind) filter (event.kind is not null), []) as kinds
    from steps as step
    left join events as event
        on event.team = step.team
        and event.kind in (select unnest(getvariable('moment_kinds')))
        and event.frame > step.frame - getvariable('step_frames') and event.frame <= step.frame
    group by all
),
triggers as (
    select team, frame, kind
    from events
    where kind in (select unnest(getvariable('moment_kinds')))
        and frame between getvariable('tick_frames') and getvariable('last_frame')
    qualify frame = min(frame) over (
        partition by team, frame // getvariable('debounce_frames')
    )
),
binned as (
    select team, frame,
        list(distinct kind order by kind) as kinds
    from triggers
    group by team, frame
)

select team, frame, true as tick, []::varchar[] as kinds from ticks
union all
select team, frame, false, kinds
from binned
where getvariable('step_frames') = 0
    and frame % getvariable('tick_frames') >= getvariable('debounce_frames')
union all
select team, frame, false, kinds from step_kinds;

-- The player's army when the moment comes: a moment without one is left out.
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
semi join moment_army using (team, frame)
where moment.frame + getvariable('horizon_frames') <= getvariable('game_end_frame');
