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
-- stays at its creation coordinates and has a separate timeline of health changes,
-- so it joins only the small `health` table instead of `moving_states`.
create or replace temp table unit_states as
select
    unit.match_id,
    unit.frame,
    unit.viewer_team,
    unit.side,
    unit.in_sight,
    unit.unit_id,
    unit.from_frame,
    life.unit_order,
    life.type,
    life.class_index,
    life.moves,
    if(line.frame >= unit.from_frame, line.x, life.created_x)::float as x,
    if(line.frame >= unit.from_frame, line.z, life.created_z)::float as z,
    coalesce(
        if(line.health.frame >= unit.from_frame, line.health.value, null)::float / 100::float,
        'nan'::float
    ) as health,
    if(line.frame >= unit.from_frame, unit.frame - line.frame, 0)::integer as place_age,
    life.finished_frame <= unit.frame as finished,
    case
        when life.finished_frame <= unit.frame then 1::float
        when line.build.frame >= unit.from_frame and line.build.value is not null
            then line.build.value::float / 100::float
        else 0::float
    end as build
from units_in_view as unit
join lives as life
    on life.match_id = unit.match_id
    and life.unit_id = unit.unit_id
    and life.from_frame = unit.from_frame
    and (life.moves or life.finished_frame > unit.frame)
asof left join moving_states as line
    on line.match_id = unit.match_id
    and line.unit_id = unit.unit_id
    and line.frame <= unit.frame

union all

select
    unit.match_id,
    unit.frame,
    unit.viewer_team,
    unit.side,
    unit.in_sight,
    unit.unit_id,
    unit.from_frame,
    life.unit_order,
    life.type,
    life.class_index,
    life.moves,
    life.created_x::float as x,
    life.created_z::float as z,
    coalesce(
        if(line.frame >= unit.from_frame, line.health_pct, null)::float / 100::float,
        'nan'::float
    ) as health,
    0::integer as place_age,
    true as finished,
    1::float as build
from units_in_view as unit
join lives as life
    on life.match_id = unit.match_id
    and life.unit_id = unit.unit_id
    and life.from_frame = unit.from_frame
    and not life.moves
    and life.finished_frame <= unit.frame
asof left join health as line
    on line.match_id = unit.match_id
    and line.unit_id = unit.unit_id
    and line.frame <= unit.frame;

drop table if exists units_in_view;
