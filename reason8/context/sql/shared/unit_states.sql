-- Where each unit of a view is at its moment and how healthy. A unit that moves, or is
-- being built, is where its latest place or position up to the moment says (the place when
-- both are of one frame), and as healthy as the later of its latest snapshot and position
-- says. A finished structure stays where it was created, and its health is in the health
-- lines. A unit being built is as far as its latest snapshot says, not built at all before
-- the first. Lines from before the life began are another unit's of the same id.
create or replace temp table unit_states as
with viewed as materialized (
    -- with what the unit's life says: only a unit that moves or is being built has places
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

-- each unit is joined to the lines its kind has only: most units of a view are finished
-- structures
moving_or_built as (
    select
        unit.*,
        if(place.frame >= unit.from_frame, place.frame, null) as place_frame,
        place.x as place_x,
        place.z as place_z,
        if(position.frame >= unit.from_frame, position.frame, null) as position_frame,
        position.x as position_x,
        position.z as position_z,
        position.health_pct as position_health_pct,
        if(snapshot.frame >= unit.from_frame, snapshot.frame, null) as snapshot_frame,
        snapshot.health_pct as snapshot_health_pct,
        snapshot.build_pct as snapshot_build_pct
    from (select * from viewed where has_places) as unit
    asof left join places as place
        on place.match_id = unit.match_id
        and place.unit_id = unit.unit_id
        and place.frame <= unit.frame
    asof left join positions as position
        on position.match_id = unit.match_id
        and position.unit_id = unit.unit_id
        and position.frame <= unit.frame
    asof left join snapshots as snapshot
        on snapshot.match_id = unit.match_id
        and snapshot.unit_id = unit.unit_id
        and snapshot.frame <= unit.frame
),

standing as (
    select
        unit.*,
        if(structure.frame >= unit.from_frame, structure.health_pct, null)
            as structure_health_pct
    from (select * from viewed where not has_places) as unit
    asof left join health as structure
        on structure.match_id = unit.match_id
        and structure.unit_id = unit.unit_id
        and structure.frame <= unit.frame
),

with_lines as (
    select * from moving_or_built
    union all by name
    select * from standing
),

placed as (
    select
        *,
        has_places and (place_frame is not null or position_frame is not null) as was_placed,
        coalesce(position_frame, -1) > coalesce(place_frame, -1) as position_is_later
    from with_lines
)

select
    match_id,
    frame,
    viewer_team,
    side,
    in_sight,
    unit_id,
    from_frame,
    unit_order,
    type,
    class_index,
    moves_in_last_life,
    case
        when not was_placed then created_x
        when position_is_later then position_x::float
        else place_x::float
    end as x,
    case
        when not was_placed then created_z
        when position_is_later then position_z::float
        else place_z::float
    end as z,
    coalesce(
        case
            when not has_places then structure_health_pct
            when coalesce(position_frame, -1) > coalesce(snapshot_frame, -1)
                then position_health_pct
            when snapshot_frame is not null then snapshot_health_pct
        end::float / 100::float,
        'nan'::float
    ) as health,
    if(was_placed, frame - greatest(place_frame, position_frame), 0)::integer as place_age,
    finished,
    case
        when finished then 1::float
        when snapshot_frame is not null and snapshot_build_pct is not null
            then snapshot_build_pct::float / 100::float
        else 0::float
    end as build
from placed;
