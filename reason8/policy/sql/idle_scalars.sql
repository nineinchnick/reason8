-- What each sample's team has standing idle at its state frame, without the builder the
-- sample is for: the count and build power of its idle mobile builders by kind; and
-- whether that builder itself is idle, a factory by its played-back queue, and for how
-- many seconds it has been.
with others as (
    select
        sample.sample_index,
        count(*) filter (idle.builder_kind = 'commander') as idle_commanders,
        count(*) filter (idle.builder_kind = 'construction') as idle_constructors,
        count(*) filter (idle.builder_kind = 'resurrector') as idle_resurrectors,
        coalesce(sum(idle.build_power) filter (idle.builder_kind = 'commander'), 0)
            as idle_power_commanders,
        coalesce(sum(idle.build_power) filter (idle.builder_kind = 'construction'), 0)
            as idle_power_constructors,
        coalesce(sum(idle.build_power) filter (idle.builder_kind = 'resurrector'), 0)
            as idle_power_resurrectors
    from sample_rows as sample
    join idle_builders as idle
        on idle.team = sample.team
        and idle.from_frame <= sample.state_frame
        and idle.until_frame > sample.state_frame
        and idle.unit_id is distinct from sample.builder_id
    group by sample.sample_index
),

asked_mobile as (
    select sample.sample_index, max(sample.state_frame - idle.from_frame) as idle_frames
    from sample_rows as sample
    join idle_builders as idle
        on idle.unit_id = sample.builder_id
        and idle.team = sample.team
        and idle.from_frame <= sample.state_frame
        and idle.until_frame > sample.state_frame
    group by sample.sample_index
),

asked_factory as (
    select
        sample.sample_index,
        factory.owner = sample.team and factory.state = 2 as idle,
        sample.state_frame - factory.frame as idle_frames
    from sample_rows as sample
    asof join factory_states as factory
        on factory.unit_id = sample.builder_id and factory.frame <= sample.state_frame
)

select
    sample.sample_index,
    coalesce(others.idle_commanders, 0) as idle_commanders,
    coalesce(others.idle_constructors, 0) as idle_constructors,
    coalesce(others.idle_resurrectors, 0) as idle_resurrectors,
    coalesce(others.idle_power_commanders, 0) as idle_power_commanders,
    coalesce(others.idle_power_constructors, 0) as idle_power_constructors,
    coalesce(others.idle_power_resurrectors, 0) as idle_power_resurrectors,
    (asked_mobile.sample_index is not null or coalesce(asked_factory.idle, false))::integer
        as builder_idle,
    coalesce(
        asked_mobile.idle_frames, if(asked_factory.idle, asked_factory.idle_frames, 0), 0
    ) / 30 as builder_idle_seconds
from sample_rows as sample
left join others using (sample_index)
left join asked_mobile using (sample_index)
left join asked_factory using (sample_index)
order by sample.sample_index;
