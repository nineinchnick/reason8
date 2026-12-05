-- The other entities of a sample, each group cut and placed like the army: the nearest to
-- any of the moment's places first, up to the group's limit.

-- The enemies in sight or on radar; flags: 1 in sight, 2 moves.
create or replace temp table sample_enemies as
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
    from view_enemies as unit
    join moment_places as moment
        on moment.match_id = unit.match_id
        and moment.team = unit.team
        and moment.frame = unit.frame
    qualify position < getvariable('max_enemies')
)

select
    match_id,
    team,
    frame,
    position,
    type::smallint as type,
    map_units(x - centre_x) as dx,
    map_units(z - centre_z) as dz,
    health_percent(health) as health,
    (in_sight::integer + 2 * moves::integer)::utinyint as flags
from nearest;

-- The own units and structures hurt lately, events as near as each other the earlier
-- first; flags: 4 lost, 2 moves. Ages in seconds.
create or replace temp table sample_hurt as
with nearest as (
    select
        event.*,
        moment.centre_x,
        moment.centre_z,
        row_number() over (
            partition by event.match_id, event.team, event.frame
            order by
                squared_distance_to_nearest(event.x, event.z, moment.places),
                event.age desc,
                event.hurt_order
        ) - 1 as position
    from view_hurt as event
    join moment_places as moment
        on moment.match_id = event.match_id
        and moment.team = event.team
        and moment.frame = event.frame
    qualify position < getvariable('max_hurt')
)

select
    match_id,
    team,
    frame,
    position,
    class::tinyint as class,
    map_units(x - centre_x) as dx,
    map_units(z - centre_z) as dz,
    byte(age / getvariable('frames_per_second')) as age,
    (4 * lost::integer + 2 * moves::integer)::utinyint as flags
from nearest;

-- The remembered enemies; flags: 2 moves. Ages in `remembered_age_frames`.
create or replace temp table sample_remembered as
with nearest as (
    select
        unit.*,
        moment.centre_x,
        moment.centre_z,
        row_number() over (
            partition by unit.match_id, unit.team, unit.frame
            order by
                squared_distance_to_nearest(unit.x, unit.z, moment.places),
                unit.unit_id
        ) - 1 as position
    from view_remembered as unit
    join moment_places as moment
        on moment.match_id = unit.match_id
        and moment.team = unit.team
        and moment.frame = unit.frame
    qualify position < getvariable('max_remembered')
)

select
    match_id,
    team,
    frame,
    position,
    type::smallint as type,
    map_units(x - centre_x) as dx,
    map_units(z - centre_z) as dz,
    byte(age / getvariable('remembered_age_frames')) as age,
    (2 * moves::integer)::utinyint as flags
from nearest;

-- The allies' army.
create or replace temp table sample_allies as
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
    from view_allies as unit
    join moment_places as moment
        on moment.match_id = unit.match_id
        and moment.team = unit.team
        and moment.frame = unit.frame
    qualify position < getvariable('max_allies')
)

select
    match_id,
    team,
    frame,
    position,
    type::smallint as type,
    map_units(x - centre_x) as dx,
    map_units(z - centre_z) as dz,
    health_percent(health) as health
from nearest;
