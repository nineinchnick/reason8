-- Resource stall rates and per-frame side metal income from state.resources.parquet.
-- Excludes NULL and non-positive-storage samples from each resource's stall denominator.
-- Sums per-frame side metal income and averages across frames within +/- `income_window_frames`
-- (30 s) of each checkpoint.
-- Inputs: variables `resources_file`, `frames_per_minute`, `last_frame`, `income_window_frames`;
--         temp table `teams`.
create or replace temp table resource_stalls_by_side as
with r as (
    select
        r.frame,
        r.metal,
        r.metal_storage,
        r.metal_pull,
        r.metal_income,
        r.energy,
        r.energy_storage,
        r.energy_pull,
        r.energy_income,
        t.ally_team
    from read_parquet(getvariable('resources_file')) as r
    join teams as t using (team)
    where r.frame >= getvariable('frames_per_minute')
)
select
    ally_team,
    case
        when frame < 10 * getvariable('frames_per_minute') then '0-10'
        when frame < 20 * getvariable('frames_per_minute') then '10-20'
        when frame < 30 * getvariable('frames_per_minute') then '20-30'
        else '30+'
    end as window_label,
    avg(
        case
            when metal is null
              or metal_storage is null
              or metal_pull is null
              or metal_income is null
              or metal_storage <= 0
                then null
            when metal < 0.02 * metal_storage and metal_pull > metal_income
                then 1.0
            else 0.0
        end
    ) as metal_stall,
    count(
        case
            when metal is not null
             and metal_storage is not null
             and metal_pull is not null
             and metal_income is not null
             and metal_storage > 0
                then 1
        end
    ) as metal_stall_samples,
    avg(
        case
            when energy is null
              or energy_storage is null
              or energy_pull is null
              or energy_income is null
              or energy_storage <= 0
                then null
            when energy < 0.02 * energy_storage and energy_pull > energy_income
                then 1.0
            else 0.0
        end
    ) as energy_stall,
    count(
        case
            when energy is not null
             and energy_storage is not null
             and energy_pull is not null
             and energy_income is not null
             and energy_storage > 0
                then 1
        end
    ) as energy_stall_samples,
    bool_or(
        (metal is not null and not isfinite(metal::double))
        or (metal_storage is not null and not isfinite(metal_storage::double))
        or (metal_pull is not null and not isfinite(metal_pull::double))
        or (metal_income is not null and not isfinite(metal_income::double))
    ) as bad_metal_values,
    bool_or(
        (energy is not null and not isfinite(energy::double))
        or (energy_storage is not null and not isfinite(energy_storage::double))
        or (energy_pull is not null and not isfinite(energy_pull::double))
        or (energy_income is not null and not isfinite(energy_income::double))
    ) as bad_energy_values
from r
group by ally_team, window_label;

create or replace temp table metal_income_by_side as
with r as (
    select r.frame, r.team, r.metal_income, t.ally_team
    from read_parquet(getvariable('resources_file')) as r
    join teams as t using (team)
),
cp as (
    select * from (
        values
            (10, 10 * getvariable('frames_per_minute')),
            (20, 20 * getvariable('frames_per_minute')),
            (30, 30 * getvariable('frames_per_minute'))
    ) as v(minute, target_frame)
    where target_frame <= getvariable('last_frame')
),
per_frame as (
    select
        cp.minute,
        r.ally_team,
        r.frame,
        sum(r.metal_income) as frame_side_income,
        bool_or(r.metal_income is not null and not isfinite(r.metal_income::double))
            as bad_income
    from r
    join cp
      on r.frame between cp.target_frame - getvariable('income_window_frames')
                     and cp.target_frame + getvariable('income_window_frames')
    where r.metal_income is not null
    group by cp.minute, r.ally_team, r.frame
)
select
    minute,
    ally_team,
    avg(frame_side_income) as side_metal_income,
    count(*) as income_frames,
    bool_or(bad_income) as bad_income
from per_frame
group by minute, ally_team;
