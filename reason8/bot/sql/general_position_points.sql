-- The cells a unit may stand in live other than the queries' own: run after the
-- general's `06_cells.sql`. The engine's interface for AIs gives a unit's middle,
-- where the export writes its base, so the library can put a unit near a cell's edge
-- in the cell across it. One row per moment, the queries' cell of such a unit in sight
-- of the team and the cell next to it, for every unit within the largest offset
-- measured (`structure_point_offset`, `mobile_point_offset`) of that edge.
create or replace temp table placed_units as
select
    moment.team,
    moment.frame,
    life.moves,
    placed_coordinate(position.frame, position.x, life.from_frame, life.created_x) as x,
    placed_coordinate(position.frame, position.z, life.from_frame, life.created_z) as z
from moments as moment
join general_lives as life
    on life.ally_team = moment.ally_team
    and life.available_frame <= moment.frame and life.until_frame > moment.frame
asof left join positions as position
    on position.unit_id = life.unit_id and position.frame <= moment.frame
union all
select
    enemy.viewer_team,
    enemy.frame,
    life.moves,
    placed_coordinate(position.frame, position.x, life.from_frame, life.created_x),
    placed_coordinate(position.frame, position.z, life.from_frame, life.created_z)
from enemies_in_view as enemy
join teams as viewer on viewer.team = enemy.viewer_team
join general_lives as life
    on life.unit_id = enemy.unit_id and life.from_frame = enemy.from_frame
asof left join enemy_positions as position
    on position.unit_id = enemy.unit_id and position.from_frame = enemy.from_frame
    and position.ally_team = viewer.ally_team
    and position.in_sight = enemy.in_sight and position.frame <= enemy.frame
where enemy.in_sight;

create or replace temp table position_points as
with placed as (
    select
        team,
        frame,
        x,
        z,
        cell_of(x, z) as cell,
        if(moves, getvariable('mobile_point_offset'), getvariable('structure_point_offset'))
            as reach
    from placed_units
),

steps(step) as (values (-1), (0), (1))

select distinct
    placed.team,
    placed.frame,
    placed.cell.cx,
    placed.cell.cz,
    placed.cell.cx + across.step as other_cx,
    placed.cell.cz + down.step as other_cz
from placed, steps as across, steps as down
where (across.step <> 0 or down.step <> 0)
    and placed.cell.cx + across.step between 0 and getvariable('columns') - 1
    and placed.cell.cz + down.step between 0 and getvariable('rows') - 1
    and case across.step
        when -1 then placed.x - placed.cell.cx * getvariable('cell') <= placed.reach
        when 1 then (placed.cell.cx + 1) * getvariable('cell') - placed.x <= placed.reach
        else true
    end
    and case down.step
        when -1 then placed.z - placed.cell.cz * getvariable('cell') <= placed.reach
        when 1 then (placed.cell.cz + 1) * getvariable('cell') - placed.z <= placed.reach
        else true
    end;
