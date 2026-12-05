-- The units of a team's view (`TeamView.units`): each with its side, where it is, its
-- health and build progress, and what it works on. An enemy on radar only has the radar
-- blip's type. The task is that of the last work line of the unit's id up to the moment,
-- whichever life had it; -1 for a unit without work lines, which most units are: only
-- those with any are looked up.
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
    unit.x,
    unit.z,
    unit.health,
    unit.build,
    unit.finished,
    unit.in_sight,
    unit.place_age,
    coalesce(tasks.task_index, -1)::tinyint as task
from unit_states as unit
left join tasks
    on tasks.match_id = unit.match_id
    and tasks.frame = unit.frame
    and tasks.viewer_team = unit.viewer_team
    and tasks.unit_id = unit.unit_id;
