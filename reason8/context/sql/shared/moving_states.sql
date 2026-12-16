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
