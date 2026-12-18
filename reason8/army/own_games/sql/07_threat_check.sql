-- Deaths summed at `reason8 eval fights`'s threats as eval fights sums them: per threat of
-- ``threat_events`` (team, threat, frame, x, z), the metal and value of the team's units
-- destroyed, and of the enemy's the team's side destroyed, from the threat's first event
-- to `tail_frames` after its last, within `around` of any event
-- (`reason8.analysis.threat_outcomes.threat_rows`). ``threat_deaths`` holds the deaths
-- summed (unit_id, frame, team, ally, killer_ally, metal, value, x, z): eval fights' own,
-- which checks these sums against eval fights', or those of `Deaths.of`, which tells how
-- far the two destroyer rules part.
create or replace temp table threat_check as
with spans as (
    select team, threat, min(frame) as first_frame, max(frame) as last_frame
    from threat_events
    group by all
),
near as (
    select distinct span.team, span.threat, death.unit_id, death.frame
    from spans as span
    join threat_deaths as death
        on death.frame >= span.first_frame
        and death.frame <= least(
            span.last_frame + getvariable('tail_frames'), getvariable('last_frame')
        )
    join threat_events as event
        on event.team = span.team
        and event.threat = span.threat
        and (death.x - event.x) ** 2 + (death.z - event.z) ** 2 <= getvariable('around') ** 2
),
counted as (
    select
        span.team,
        span.threat,
        death.metal,
        death.value,
        death.team = span.team as lost,
        death.ally <> side.ally_team and death.killer_ally = side.ally_team as killed
    from spans as span
    join teams as side on side.team = span.team
    left join near on near.team = span.team and near.threat = span.threat
    left join threat_deaths as death on death.unit_id = near.unit_id and death.frame = near.frame
)
select
    team,
    threat,
    coalesce(sum(value) filter (where lost), 0) as lost_value,
    coalesce(sum(value) filter (where killed), 0) as killed_value,
    coalesce(sum(metal) filter (where lost), 0) as lost_metal,
    coalesce(sum(metal) filter (where killed), 0) as killed_metal
from counted
group by all;
