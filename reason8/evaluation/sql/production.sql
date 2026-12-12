-- A builder ID may have belonged to several units, even within a frame. Look up
-- its latest creation or destruction at the time the fighter was started.
create temp table fighter_completions as
with changes as (
    select events.*, unit_types.kind as unit_kind, unit_types.metal
    from events
    left join unit_types using (unit_def)
    where events.kind in ('created', 'destroyed')
),

factory_builds as (
    select fighter.unit_id, fighter.event_order, fighter.metal
    from changes as fighter
    asof join changes as builder
        on fighter.builder = builder.unit_id
        and fighter.event_order >= builder.event_order
    where fighter.kind = 'created' and fighter.unit_kind = 'fighter'
        and fighter.resurrected_from is null
        and builder.kind = 'created' and builder.unit_kind = 'factory'
)

-- Skip transfers and credit the team at the first finish. A destruction or
-- another creation for this ID before that finish cancels the build.
select outcome.team, outcome.frame, outcome.event_order, build.metal
from factory_builds as build
asof join (select * from events where kind in ('created', 'destroyed', 'finished')) as outcome
    on build.unit_id = outcome.unit_id
    and build.event_order < outcome.event_order
where outcome.kind = 'finished';

select team, minute, sum(metal order by event_order) as produced
from fighter_completions
join checkpoints on fighter_completions.frame <= checkpoints.frame
group by team, minute;
