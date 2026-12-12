-- Use the same single-precision inputs for the squared distances as the model.
create or replace temp macro distance_between(dx, dz) as
    sqrt(dx * dx + dz * dz)::float;

-- The last reported position before the MOVE and one second earlier.
-- Before the first sample in this life only the starting point is known.
create or replace temp table observations as
select
    decision.player_slot,
    decision.step_index,
    decision.frame,
    life.unit_id,
    life.unit_def,
    life.class,
    life.speed,
    life.range,
    life.metal,
    list_contains(decision.truth, life.unit_id) as selected,
    decision.gap,
    len(decision.previous) as previous_size,
    decision.shift,
    decision.formation,
    decision.moves,
    past.group_size,
    decision.frame - past.frame as age,
    decision.moves - past.moves as moves_since,
    past.orders,
    coalesce(past.gesture_seq = decision.last_gesture, false) as repeat,
    distance_between(past.point_x - past.center_x, past.point_z - past.center_z) as radius,
    distance_between(decision.center_x - past.center_x, decision.center_z - past.center_z)
        as group_distance,
    if(life.finished_frame < decision.frame, decision.frame - life.finished_frame, 0)
        as finished_age,
    if(sample.frame >= life.from_frame, sample.x, life.born_x)::float as x,
    if(sample.frame >= life.from_frame, sample.z, life.born_z)::float as z,
    if(sample.frame >= life.from_frame, sample.health_pct, null) as health,
    if(older.frame >= life.from_frame, older.x, life.born_x)::float as old_x,
    if(older.frame >= life.from_frame, older.z, life.born_z)::float as old_z,
    if(older.frame >= life.from_frame, older.health_pct, null) as old_health,
    decision.center_x,
    decision.center_z,
    past.point_x,
    past.point_z
from decisions as decision
join army_lives as life
    on life.player_slot = decision.player_slot
    and life.from_frame < decision.frame
    and (life.until_frame is null or decision.frame <= life.until_frame)
    and (not getvariable('finished_only') or life.finished_frame < decision.frame)
asof left join unit_orders as past
    on past.unit_id = life.unit_id and past.from_frame = life.from_frame
    and past.frame < decision.frame
asof left join positions as sample
    on sample.unit_id = life.unit_id and sample.frame < decision.frame
asof left join positions as older
    on older.unit_id = life.unit_id and older.frame < decision.frame - getvariable('second');

select
    player_slot, step_index, unit_id, selected,
    frame, gap, previous_size, shift, formation,
    count(*) over roster as roster,
    moves, group_size, age, moves_since, orders, repeat, radius, group_distance,
    finished_age, health, speed, range, metal, x, z,
    distance_between(x - center_x, z - center_z) as distance,
    distance_between(x - point_x, z - point_z) as to_point,
    x - point_x as offset_x,
    z - point_z as offset_z,
    count(*) over same_type as same_type,
    count(*) filter (orders is null) over same_type as fresh_type,
    count(*) filter (orders is null) over roster as unmoved,
    distance_between(x - old_x, z - old_z) as motion,
    old_health - health as damage,
    class
from observations
window
    roster as (partition by player_slot, step_index),
    same_type as (partition by player_slot, step_index, unit_def)
order by player_slot, step_index, unit_id;
