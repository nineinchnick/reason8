-- The own army units of a sample (`reason8.army.samples.FIELDS`): the `max_army` units
-- nearest to any of the moment's places, the nearest first (units as near as each other
-- in the order of the units table), placed from the moment's centre.
create or replace temp table sample_army as
with nearest as (
    select
        unit.*,
        moment.centre_x,
        moment.centre_z,
        row_number() over (
            partition by unit.match_id, unit.team, unit.frame
            order by
                squared_distance_to_nearest(unit.x, unit.z, moment.places),
                unit.unit_order
        ) - 1 as position
    from view_army as unit
    join moment_places as moment
        on moment.match_id = unit.match_id
        and moment.team = unit.team
        and moment.frame = unit.frame
    qualify position < getvariable('max_army')
),

-- the kept groups are numbered in the order their nearest unit comes
with_first_of_group as (
    select
        *,
        min(position) over (partition by match_id, team, frame, "group") as group_first_position
    from nearest
),

with_group_number as (
    select
        *,
        dense_rank() over (
            partition by match_id, team, frame, "group" >= 0
            order by group_first_position
        ) - 1 as group_number
    from with_first_of_group
)

select
    match_id,
    team,
    frame,
    position,
    unit_id,
    type::smallint as type,
    map_units(x - centre_x) as dx,
    map_units(z - centre_z) as dz,
    health_percent(health) as health,
    "order",
    if(isfinite(order_x), map_units(order_x - centre_x), 0)::smallint as order_dx,
    if(isfinite(order_x), map_units(order_z - centre_z), 0)::smallint as order_dz,
    if(order_age >= 0, byte(order_age / getvariable('frames_per_second')), 255)::utinyint
        as order_age,
    if("group" >= 0 and group_number < getvariable('max_kept_groups'), group_number, -1)::tinyint
        as "group",
    0::utinyint as given
from with_group_number;
