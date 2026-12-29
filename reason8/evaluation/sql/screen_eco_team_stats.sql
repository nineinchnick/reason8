-- End-of-game team_stats seat coverage and non-null verification for metal overflow.
-- Inputs: variables `screen_team_stats_file`, `screen_ally`, `last_frame`,
--                   `team_stats_tolerance_frames`;
--         temp table `teams`.
create or replace temp table screen_end_team_stats as
with nearest as (
    select
        ts.team,
        ts.metal_produced,
        ts.metal_excess,
        row_number() over (
            partition by ts.team
            order by abs(ts.frame - getvariable('last_frame')) asc, ts.frame asc
        ) as rn
    from read_parquet(getvariable('screen_team_stats_file')) as ts
    join teams as t using (team)
    where t.ally_team = getvariable('screen_ally')
      and abs(ts.frame - getvariable('last_frame')) <= getvariable('team_stats_tolerance_frames')
)
select
    count(distinct team)::bigint as teams_present,
    count(distinct team) filter (
        where metal_produced is not null
          and metal_excess is not null
          and isfinite(metal_produced::double)
          and isfinite(metal_excess::double)
    )::bigint as valid_teams,
    coalesce(
        bool_or(
            (metal_produced is not null and not isfinite(metal_produced::double))
            or (metal_excess is not null and not isfinite(metal_excess::double))
        ),
        false
    ) as bad_values,
    coalesce(sum(metal_produced::double), 0.0) as metal_produced,
    coalesce(sum(metal_excess::double), 0.0) as metal_excess
from nearest
where rn = 1;
