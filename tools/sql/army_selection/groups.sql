-- A single switch prediction per MOVE. Compare the units that received the
-- previous order in their current life (1) with the rest of the army (0).
select
    match_id, player_slot, step_index,
    first(frame) as frame,
    first(gap) as gap,
    first(previous_size) as previous_size,
    first(shift) as shift,
    first(formation) as formation,
    first(moves) as moves,
    first(unmoved) as unmoved,
    first(roster) as army_size,
    sum(repeat)::float as remaining,
    avg(columns(getvariable('attributes'))) filter (repeat = 0)::float as "\0_0_mean",
    max(columns(getvariable('attributes'))) filter (repeat = 0) as "\0_0_max",
    min(columns(getvariable('attributes'))) filter (repeat = 0) as "\0_0_min",
    avg(columns(getvariable('attributes'))) filter (repeat = 1)::float as "\0_1_mean",
    max(columns(getvariable('attributes'))) filter (repeat = 1) as "\0_1_max",
    min(columns(getvariable('attributes'))) filter (repeat = 1) as "\0_1_min"
from candidates
group by match_id, player_slot, step_index
order by match_id, player_slot, step_index;
