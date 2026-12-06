-- The state after each observation of a moving unit or one under construction.
-- A position updates coordinates and health. A place updates coordinates, and a
-- snapshot also updates health and build progress. Carry the observation frame
-- with each percentage: a later life of the same unit id cannot inherit it.
create or replace temp table moving_states as
with observations as (
    select
        match_id,
        unit_id,
        frame,
        x,
        z,
        true as is_place,
        if(health_pct is not null, struct_pack(frame := frame, value := health_pct), null)
            as health,
        if(health_pct is not null, struct_pack(frame := frame, value := build_pct), null)
            as build
    from places
    union all
    select
        match_id,
        unit_id,
        frame,
        x,
        z,
        false,
        struct_pack(frame := frame, value := health_pct),
        null
    from positions
)

select
    match_id,
    unit_id,
    frame,
    x,
    z,
    last_value(health ignore nulls) over history as health,
    last_value(build ignore nulls) over history as build
from observations
window history as (
    partition by match_id, unit_id order by frame, is_place
    rows between unbounded preceding and current row
)
-- On a shared frame apply the position first, then the place, and keep the result.
qualify lead(frame) over history is distinct from frame;

-- Look up the latest observation once per unit in the view. A finished structure
-- stays at its creation coordinates and has a separate timeline of health changes.
create or replace temp table unit_states as
with viewed as (
    select
        unit.*,
        life.unit_order,
        life.type,
        life.class_index,
        life.created_x,
        life.created_z,
        life.moves_in_last_life,
        life.finished_frame <= unit.frame as finished,
        life.moves or life.finished_frame > unit.frame as has_places
    from units_in_view as unit
    join lives as life
        on life.match_id = unit.match_id
        and life.unit_id = unit.unit_id
        and life.from_frame = unit.from_frame
),

observations as (
    select match_id, unit_id, frame, true as has_places, x, z, health, build
    from moving_states
    union all
    select match_id, unit_id, frame, false, null, null,
        struct_pack(frame := frame, value := health_pct), null
    from health
)

select
    unit.match_id,
    unit.frame,
    unit.viewer_team,
    unit.side,
    unit.in_sight,
    unit.unit_id,
    unit.from_frame,
    unit.unit_order,
    unit.type,
    unit.class_index,
    unit.moves_in_last_life,
    if(unit.has_places and line.frame >= unit.from_frame, line.x, unit.created_x)::float as x,
    if(unit.has_places and line.frame >= unit.from_frame, line.z, unit.created_z)::float as z,
    coalesce(
        if(line.health.frame >= unit.from_frame, line.health.value, null)::float / 100::float,
        'nan'::float
    ) as health,
    if(unit.has_places and line.frame >= unit.from_frame, unit.frame - line.frame, 0)::integer
        as place_age,
    unit.finished,
    case
        when unit.finished then 1::float
        when line.build.frame >= unit.from_frame and line.build.value is not null
            then line.build.value::float / 100::float
        else 0::float
    end as build
from viewed as unit
asof left join observations as line
    on line.match_id = unit.match_id
    and line.unit_id = unit.unit_id
    and line.has_places = unit.has_places
    and line.frame <= unit.frame;
