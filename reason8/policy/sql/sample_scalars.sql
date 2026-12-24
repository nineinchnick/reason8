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
    history.* exclude (sample_index, team, frame, busy, idle, builder_state)
from history
left join strike_air as strike using (sample_index)
left join view_totals as totals using (team, frame)
order by sample_index;
