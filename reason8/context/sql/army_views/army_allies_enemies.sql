-- The army steps as orders to single units: one row per game, unit and frame, the last step of
-- the frame that went to the unit.
create or replace temp table unit_orders as
with step_units as (
    select
        steps.match_id,
        unnest(steps.unit_ids) as unit_id,
        steps.frame,
        steps.step_order,
        coalesce(order_commands.order_index, getvariable('other_order')) as order_index,
        coalesce(steps.point_x, 'nan')::float as order_x,
        coalesce(steps.point_z, 'nan')::float as order_z,
        coalesce(steps.group_id, -1)::integer as group_id
    from steps
    left join order_commands on order_commands.command = steps.command
)

select *
from step_units
where unit_id is not null
qualify row_number() over (partition by match_id, unit_id, frame order by step_order desc) = 1;

-- The viewer's own army (`ArmyView.army`): each unit with its current order, the last
-- step up to the moment that went to it in its current life.
create or replace temp table view_army as
select
    unit.match_id,
    unit.frame,
    unit.viewer_team as team,
    unit.unit_id,
    unit.type,
    unit.class_index::smallint as class,
    unit.x,
    unit.z,
    unit.health,
    unit.place_age,
    if(last_order.frame >= unit.from_frame, last_order.order_index, -1)::tinyint as "order",
    if(last_order.frame >= unit.from_frame, last_order.order_x, 'nan'::float) as order_x,
    if(last_order.frame >= unit.from_frame, last_order.order_z, 'nan'::float) as order_z,
    if(last_order.frame >= unit.from_frame, unit.frame - last_order.frame, -1)::integer
        as order_age,
    if(last_order.frame >= unit.from_frame, last_order.group_id, -1) as "group",
    unit.unit_order
from unit_states as unit
asof left join unit_orders as last_order
    on last_order.match_id = unit.match_id
    and last_order.unit_id = unit.unit_id
    and last_order.frame <= unit.frame
where unit.side = 'own';

-- The allies' army (`ArmyView.allies`).
create or replace temp table view_allies as
select
    match_id,
    frame,
    viewer_team as team,
    unit_id,
    type,
    class_index::smallint as class,
    x,
    z,
    health,
    unit_order
from unit_states
where side = 'ally';

-- The enemies in sight or on radar (`ArmyView.enemies`). On radar only the team knows
-- neither the type, the health nor whether the unit moves, and its place is off by
-- radar's error.
create or replace temp table view_enemies as
with enemies as (
    select *, radar_error(unit_id, frame) as error
    from unit_states
    where side = 'enemy'
)

select
    match_id,
    frame,
    viewer_team as team,
    unit_id,
    if(in_sight, type, getvariable('radar_type')) as type,
    if(in_sight, class_index, -1)::smallint as class,
    if(in_sight, x, x + error.x) as x,
    if(in_sight, z, z + error.z) as z,
    if(in_sight, health, 'nan'::float) as health,
    in_sight,
    moves or not in_sight as moves,
    unit_order
from enemies;

drop table if exists unit_states;
