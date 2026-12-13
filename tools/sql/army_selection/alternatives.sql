-- Pick the replacement group unconditionally, before predicting a switch.
-- Score both groups from the same observation. No current selections or
-- destinations may enter the comparison.
with ranked as (
    select *,
        row_number() over (
            partition by match_id, player_slot, step_index
            order by probability desc, unit_id
        ) as priority
    from proposed
), recipients as (
    select *,
        (probability >= 0.5 or priority = 1) as alternative,
        to_point / nullif(speed, 0) as travel,
        motion / nullif(speed, 0) as pace,
        to_point / nullif(motion, 0) as remaining_motion
    from ranked
)
select match_id, player_slot, step_index,
    list(unit_id order by unit_id) filter (alternative) as proposal,
    countif(alternative)::float as proposed_size,
    countif(alternative and repeat = 1)::float as retained,
    avg(probability) filter (alternative)::float as confidence,
    avg(columns(getvariable('comparison'))) filter (alternative)::float as "other_\0",
    avg(columns(getvariable('comparison'))) filter (repeat = 1)::float as "prior_\0"
from recipients
group by match_id, player_slot, step_index
order by match_id, player_slot, step_index;
