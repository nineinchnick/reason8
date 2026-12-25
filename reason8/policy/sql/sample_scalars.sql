-- An order reads its factory's repeat as the look at the factory found it, and is labelled
-- with what the look left (`factory_looks`), and with whether it took the place of the queue
-- it found, if any. A factory without orders reads its repeat now.
-- Look up the latest factory state by unit first. Checking ownership in the
-- join would carry a factory's old state past a transfer or destruction.
with history as (
    select
        sample.sample_index,
        sample.team,
        sample.state_frame as frame,
        counts.busy,
        counts.idle,
        if(factory.owner = sample.team, factory.state, 0) as builder_state,
        coalesce(sample.step_income, reading.metal_income) as metal_income,
        reading.* exclude (team, frame, metal_income)
    from sample_rows as sample
    asof left join factory_counts as counts
        on counts.team = sample.team and counts.frame <= sample.state_frame
    asof left join factory_states as factory
        on factory.unit_id = sample.builder_id and factory.frame <= sample.state_frame
    asof left join resource_readings as reading
        on reading.team = sample.team and reading.frame <= sample.state_frame
),

repeat_reads as (
    select
        sample.sample_index,
        sample.builder_id,
        sample.team,
        look.after_frame,
        look.replaces,
        coalesce(look.before_frame, sample.state_frame) as before_frame
    from sample_rows as sample
    left join factory_looks as look
        on look.builder_id = sample.builder_id
        and look.player_slot = sample.team
        and look.batch_index = sample.batch_index
),

repeats as (
    select
        look.sample_index,
        coalesce(before.repeating, false)::integer as factory_repeat,
        if(look.after_frame is null, -1, coalesce(after.repeating, false)::integer)
            as factory_repeat_after,
        case
            when look.replaces then 1
            when look.after_frame is not null and found.owner = look.team and found.state = 1 then 0
            else -1
        end as replaces_queue
    from repeat_reads as look
    asof left join factory_repeats as before
        on before.unit_id = look.builder_id and before.frame <= look.before_frame
    asof left join factory_repeats as after
        on after.unit_id = look.builder_id and after.frame <= look.after_frame
    asof left join factory_states as found
        on found.unit_id = look.builder_id and found.frame <= look.before_frame
)

select
    totals.* exclude (team, frame),
    totals.unfinished_metal_remaining / if(isfinite(metal_income) and metal_income > 1, metal_income, 1)
        as unfinished_metal_seconds,
    greatest(0, busy - if(builder_state = 1, 1, 0)) as busy_factories,
    greatest(0, idle - if(builder_state = 2, 1, 0)) as idle_factories,
    coalesce(strike.enemy_strike_air_distance, getvariable('no_strike_air'))
        as enemy_strike_air_distance,
    strike.enemy_strike_air_within_2000,
    strike.enemy_strike_air_within_4000,
    repeats.factory_repeat,
    repeats.factory_repeat_after,
    repeats.replaces_queue,
    history.* exclude (sample_index, team, frame, busy, idle, builder_state)
from history
join repeats using (sample_index)
left join strike_air as strike using (sample_index)
left join view_totals as totals using (team, frame)
order by sample_index;
