-- Only clean points can update a unit's destination. Held updates count
-- as history after their frame, even when they are not training examples.
with groups as (
    select player_slot, frame, gesture_seq,
        avg(x) as center_x, avg(z) as center_z
    from targets
    group by player_slot, frame, gesture_seq
    qualify row_number() over (
        partition by player_slot, frame order by gesture_seq desc
    ) = 1
), individual as (
    select player_slot, frame, unit_id, x, z
    from targets
    qualify row_number() over (
        partition by player_slot, frame, unit_id order by gesture_seq desc
    ) = 1
), earlier as (
    select
        candidate.*,
        target.x as target_x, target.z as target_z,
        previous.center_x, previous.center_z,
        if(prior.frame > life.from_frame, prior.x, null) as prior_x,
        if(prior.frame > life.from_frame, prior.z, null) as prior_z,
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
    asof left join groups as previous
        on previous.player_slot = candidate.player_slot and candidate.frame > previous.frame
    asof left join positions as older
        on older.unit_id = candidate.unit_id and older.frame < candidate.frame - getvariable('second')
    where target.first_in_step
)
select *,
    coalesce(prior_x, center_x, x) as history_x,
    coalesce(prior_z, center_z, z) as history_z,
    count(*) over selection as recipients,
    avg(x) over selection as mean_x, avg(z) over selection as mean_z,
    avg(history_x) over selection as anchor_x, avg(history_z) over selection as anchor_z
from earlier
window selection as (partition by player_slot, step_index)
order by player_slot, step_index, unit_id;
