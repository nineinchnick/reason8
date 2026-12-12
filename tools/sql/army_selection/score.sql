-- Equal costs for adding and missing a unit. A MOVE needs a recipient even
-- if none reach half. Break ties in the same unit ID order as the inputs.
create temp macro pick(id, probability) as
    coalesce(
        list(id order by id) filter (probability >= 0.5),
        [first(id order by probability desc, id)]
    );

create temp macro overlap(chosen, actual) as
    len(list_intersect(chosen, actual)) / len(list_distinct(list_concat(chosen, actual)));

with rosters as (
    select
        match_id, player_slot, step_index,
        list(unit_id order by unit_id) as available,
        list(unit_id) filter (finished_age = 0) as building,
        first(switch) as switch,
        pick(unit_id, history) as history,
        pick(unit_id, state) as state,
        pick(unit_id, combined) as combined,
        pick(unit_id, replacement) as replacement
    from predictions
    group by match_id, player_slot, step_index
), selections as (
    -- Score the complete human selection even when the candidate list is empty.
    select
        steps.*,
        coalesce(available, []) as available,
        coalesce(switch, false) as switch,
        coalesce(list_has_any(building, combined), false) as unfinished,
        coalesce(history, []) as history,
        coalesce(state, []) as state,
        coalesce(combined, []) as combined,
        coalesce(replacement, []) as replacement,
        list_sort(list_intersect(coalesce(previous, []), coalesce(available, []))) as repeat
    from steps
    left join rosters using (match_id, player_slot, step_index)
)
select
    *,
    overlap(repeat, truth) as repeat_overlap, repeat = truth as repeat_exact,
    overlap(history, truth) as history_overlap, history = truth as history_exact,
    overlap(state, truth) as state_overlap, state = truth as state_exact,
    overlap(combined, truth) as combined_overlap, combined = truth as combined_exact,
    overlap(replacement, truth) as replacement_overlap, replacement = truth as replacement_exact
from selections
order by match_id, player_slot, step_index;
