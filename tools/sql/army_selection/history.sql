-- One game at a time. Predict the first gesture of each step. Held updates
-- can inform a later step, but nothing on the current frame may be an input.
create or replace temp table decisions as
with first_gestures as (
    select *
    from gestures
    qualify row_number() over (partition by player_slot, step_index order by gesture_seq) = 1
), last_per_frame as (
    select *
    from gestures
    qualify row_number() over (partition by player_slot, frame order by gesture_seq desc) = 1
)
select
    action.player_slot,
    action.step_index,
    action.frame,
    action.truth,
    prior.truth as previous,
    action.frame - prior.frame as gap,
    coalesce(action.truth <> prior.truth, false) as changed,
    prior.truth is not null and not list_has_any(action.truth, prior.truth) as disjoint,
    prior.gesture_seq as last_gesture,
    prior.shift,
    prior.formation,
    prior.center_x,
    prior.center_z,
    prior.moves
from first_gestures as action
asof left join last_per_frame as prior
    on action.player_slot = prior.player_slot and action.frame > prior.frame;

-- A transfer or a recycled ID starts a fresh order history. Keep unfinished
-- units here even in the finished-only comparison. The restriction applies
-- to the candidate list at prediction time, not to the player's past orders.
create or replace temp table army_lives as
select
    units.team as player_slot,
    units.unit_id,
    units.unit_def,
    units.from_frame,
    units.until_frame,
    units.finished_frame,
    units.x::float as born_x,
    units.z::float as born_z,
    types.class,
    types.speed,
    types.range,
    types.metal
from units
join types using (unit_def)
where units.moves;

-- The owner at frame F - 1 receives a command at F. Count every gesture,
-- then keep the last for each unit in a frame to break ties in the as-of join.
create or replace temp table unit_orders as
select
    recipient.unit_id,
    recipient.from_frame,
    gesture.frame,
    gesture.gesture_seq,
    gesture.moves,
    len(gesture.truth) as group_size,
    gesture.center_x,
    gesture.center_z,
    point.point_x,
    point.point_z,
    row_number() over (
        partition by recipient.unit_id, recipient.from_frame order by gesture.frame, gesture.gesture_seq
    ) as orders
from move_points as point
join gestures as gesture using (gesture_seq)
join recipients as recipient
    on recipient.seq = point.gesture_seq and recipient.unit_id = point.unit_id
qualify row_number() over (
    partition by recipient.unit_id, recipient.from_frame, gesture.frame order by gesture.gesture_seq desc
) = 1;
