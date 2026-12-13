-- Keep all updates, with the original first gesture marked before filtering.
-- A later update must not become the label for an ambiguous first gesture.
with moves as (
    select *,
        gesture_seq = min(gesture_seq) over (
            partition by match_id, player_slot, step_index
        ) as first_in_step
    from packets
    where command = 'MOVE'
), points as (
    select
        match_id, player_slot, step_index, first_in_step, gesture_seq, seq, frame,
        unnest(unit_ids) as unit_id, params[1] as x, params[3] as z,
        len(params) = 3 or (
            len(params) = 6 and via = 'COMMAND' and selection_size = 1
            and not inserted and len(unit_ids) = 1
        ) as known
    from moves
)
select * exclude (known)
from points
window gesture as (partition by match_id, player_slot, gesture_seq)
qualify bool_and(coalesce(known and isfinite(x) and isfinite(z), false)) over gesture
    and count(*) over gesture = count(distinct unit_id) over gesture
order by match_id, seq, unit_id;
