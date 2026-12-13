-- A player can put several units in a formation in one gesture. Keep the
-- separate destinations. A repeated recipient or a six-parameter order
-- makes the gesture ambiguous, including when it appears in the history.
create or replace temp table targets as
with points as (
    select
        player_slot, step_index, frame, gesture_seq,
        unnest(unit_ids) as unit_id, len(params) = 3 as point,
        params[1]::double as target_x, params[3]::double as target_z
    from packets
    where command = 'MOVE' and frame between 1 and getvariable('end_frame') - 1
), gestures as (
    select *,
        min(gesture_seq) over (partition by player_slot, step_index) = gesture_seq as first_in_step,
        bool_and(point) over action and count(*) over action = count(distinct unit_id) over action
            as unambiguous,
        avg(target_x) over action as center_x,
        avg(target_z) over action as center_z
    from points
    window action as (partition by gesture_seq)
)
select * from gestures where unambiguous;

-- Keep held updates for later orders. Nothing on the current frame is
-- available for prediction, even when two steps share a frame.
with centers as (
    select player_slot, frame, center_x, center_z
    from targets
    qualify row_number() over (
        partition by player_slot, frame order by gesture_seq desc
    ) = 1
), individual as (
    select player_slot, frame, unit_id, target_x, target_z
    from targets
    qualify row_number() over (
        partition by player_slot, frame, unit_id order by gesture_seq desc
    ) = 1
), earlier as (
    select
        candidate.*,
        target.target_x, target.target_z,
        previous.center_x, previous.center_z,
        if(prior.frame > life.from_frame, prior.target_x, null) as last_x,
        if(prior.frame > life.from_frame, prior.target_z, null) as last_z,
        if(prior.frame > life.from_frame, candidate.frame - prior.frame, null) as elapsed,
        if(older.frame >= life.from_frame, candidate.x - older.x, null) as movement_x,
        if(older.frame >= life.from_frame, candidate.z - older.z, null) as movement_z
    from candidates as candidate
    join targets as target using (player_slot, step_index, unit_id)
    join units as life on life.unit_id = candidate.unit_id
        and life.team = candidate.player_slot and life.from_frame < candidate.frame
        and (life.until_frame is null or candidate.frame <= life.until_frame)
    asof left join individual as prior
        on prior.player_slot = candidate.player_slot and prior.unit_id = candidate.unit_id
        and candidate.frame > prior.frame
    asof left join centers as previous
        on previous.player_slot = candidate.player_slot and candidate.frame > previous.frame
    asof left join positions as older
        on older.unit_id = candidate.unit_id and older.frame < candidate.frame - getvariable('second')
    where target.first_in_step
), origins as (
    select *,
        coalesce(last_x, center_x, x) as history_x,
        coalesce(last_z, center_z, z) as history_z,
        coalesce(last_x, x) as start_x,
        coalesce(last_z, z) as start_z,
        count(*) over selection as selected_count,
        avg(x) over selection as mean_x,
        avg(z) over selection as mean_z,
        avg(movement_x) over selection as mean_movement_x,
        avg(movement_z) over selection as mean_movement_z,
        avg(last_x) over selection as mean_last_x,
        avg(last_z) over selection as mean_last_z
    from earlier
    window selection as (partition by player_slot, step_index)
)
select *,
    last_x - x as remaining_x, last_z - z as remaining_z,
    x - mean_x as spread_x, z - mean_z as spread_z,
    last_x - mean_last_x as previous_spread_x, last_z - mean_last_z as previous_spread_z,
    mean_last_x - mean_x as group_remaining_x, mean_last_z - mean_z as group_remaining_z,
    center_x - x as to_center_x, center_z - z as to_center_z
from origins
order by player_slot, step_index, unit_id;
