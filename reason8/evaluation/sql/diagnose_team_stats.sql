-- Cumulative metal produced and metal overflow from state.team_stats.parquet.
-- Requires the game to reach each checkpoint, bounds sample distance to
-- `team_stats_tolerance_frames` (15 s), and breaks equidistant ties deterministically
-- toward the earlier frame.
-- Inputs: variables `team_stats_file`, `frames_per_minute`, `last_frame`,
--                   `team_stats_tolerance_frames`;
--         temp table `teams`.
create or replace temp table team_stats_by_side as
with ts as (
    select
        ts.frame,
        ts.team,
        t.ally_team,
        ts.metal_produced,
        ts.metal_used,
        ts.metal_excess
    from read_parquet(getvariable('team_stats_file')) as ts
    join teams as t using (team)
),
cp as (
    select * from (
        values
            ('10', 10 * getvariable('frames_per_minute')),
            ('20', 20 * getvariable('frames_per_minute')),
            ('30', 30 * getvariable('frames_per_minute')),
            ('end', getvariable('last_frame'))
    ) as v(label, target_frame)
    where target_frame <= getvariable('last_frame')
),
nearest as (
    select
        cp.label,
        ts.team,
        ts.ally_team,
        ts.metal_produced,
        ts.metal_used,
        ts.metal_excess,
        row_number() over (
            partition by cp.label, ts.team
            order by abs(ts.frame - cp.target_frame) asc, ts.frame asc
        ) as rn
    from ts
    cross join cp
    where abs(ts.frame - cp.target_frame) <= getvariable('team_stats_tolerance_frames')
)
select
    label,
    ally_team,
    sum(metal_produced) as metal_produced,
    sum(metal_used) as metal_used,
    sum(metal_excess) as metal_excess,
    bool_or(metal_produced is not null and not isfinite(metal_produced))
        as bad_metal_produced,
    bool_or(metal_used is not null and not isfinite(metal_used))
        as bad_metal_used,
    bool_or(metal_excess is not null and not isfinite(metal_excess))
        as bad_metal_excess
from nearest
where rn = 1
group by label, ally_team;
