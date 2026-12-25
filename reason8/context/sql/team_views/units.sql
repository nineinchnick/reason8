-- The units of a team's view (`TeamView.units`): each with its side, where it is, its
-- health and build progress, and what it works on. An enemy on radar only has the radar
-- blip's type. The task is that of the last work line of the unit's life up to the moment,
-- or -1 for a unit without work lines in its life, which most units are: only those with
-- any are looked up. The team's and its allies' structures being built have the
-- last build progress of their life in ``builds`` (`GameEntities`): the places keep none.
-- The state writes a unit's place now and then, seen or not. A place written before an enemy
-- came into sight, or onto radar, is one the team never saw: where it came in (``entries``)
-- replaces it, with no health or build progress, until the next is written.
create or replace temp table view_units as
with workers as materialized (
    select distinct match_id, unit_id
    from work
),

tasks as (
    select
        unit.match_id,
        unit.frame,
        unit.viewer_team,
        unit.unit_id,
        work_tasks.task_index
    from (select * from unit_states semi join workers using (match_id, unit_id)) as unit
    asof join work
        on work.match_id = unit.match_id
        and work.unit_id = unit.unit_id
        and work.frame <= unit.frame
    join work_tasks on work_tasks.task = work.task::varchar
    where work.frame >= unit.from_frame
),

building as (
    select
        unit.match_id,
        unit.frame,
        unit.viewer_team,
        unit.unit_id,
        reading.build_pct::float / 100::float as build
    from (
        select * from unit_states
        where side != 'enemy' and not finished and not moves
    ) as unit
    asof join builds as reading
        on reading.match_id = unit.match_id
        and reading.unit_id = unit.unit_id
        and reading.frame <= unit.frame
    where reading.frame >= unit.from_frame
),

newly_seen as (
    select
        unit.match_id,
        unit.frame,
        unit.viewer_team,
        unit.unit_id,
        entry.frame as entry_frame,
        entry.x::float as x,
        entry.z::float as z
    from (select * from unit_states where side = 'enemy' and moves) as unit
    join teams as viewer
        on viewer.match_id = unit.match_id
        and viewer.team = unit.viewer_team
    asof join entries as entry
        on entry.match_id = unit.match_id
        and entry.unit_id = unit.unit_id
        and entry.ally_team = viewer.ally_team
        and entry.in_sight = unit.in_sight
        and entry.frame <= unit.frame
    where entry.frame >= unit.from_frame
        and entry.frame > coalesce(unit.written_frame, -1)
)

select
    unit.match_id,
    unit.frame,
    unit.viewer_team as team,
    unit.unit_order,
    unit.unit_id,
    if(unit.side = 'enemy' and not unit.in_sight, getvariable('radar_type'), unit.type)::integer
        as type,
    (case unit.side when 'own' then 0 when 'ally' then 1 else 2 end)::tinyint as side,
    coalesce(newly_seen.x, unit.x) as x,
    coalesce(newly_seen.z, unit.z) as z,
    if(newly_seen.entry_frame is null, unit.health, 'nan'::float) as health,
    case
        when newly_seen.entry_frame is not null then unit.finished::integer::float
        else coalesce(building.build, unit.build)
    end as build,
    unit.finished,
    unit.in_sight,
    coalesce(unit.frame - newly_seen.entry_frame, unit.place_age)::integer as place_age,
    coalesce(tasks.task_index, -1)::tinyint as task
from unit_states as unit
left join building
    on building.match_id = unit.match_id
    and building.frame = unit.frame
    and building.viewer_team = unit.viewer_team
    and building.unit_id = unit.unit_id
left join newly_seen
    on newly_seen.match_id = unit.match_id
    and newly_seen.frame = unit.frame
    and newly_seen.viewer_team = unit.viewer_team
    and newly_seen.unit_id = unit.unit_id
left join tasks
    on tasks.match_id = unit.match_id
    and tasks.frame = unit.frame
    and tasks.viewer_team = unit.viewer_team
    and tasks.unit_id = unit.unit_id;

drop table if exists unit_states;
drop table if exists moving_states;
