-- Checkpoint metal income, strict per-seat dedup, and sampling cadence check from
-- state.resources.parquet. Verifies every expected Reason8 seat reports exactly one finite
-- non-null metal_income row per frame across +/- `income_window_frames` of
-- `screen_checkpoint_frame`, and reports frame span and max inter-frame gap for cadence checks.
-- Inputs: variables `screen_resources_file`, `screen_ally`, `screen_checkpoint_frame`,
--                   `income_window_frames`, `screen_expected_seats`, `screen_cadence`;
--         temp table `teams`.
create or replace temp table screen_checkpoint_income as
with raw_rows as (
    select
        r.frame,
        r.team,
        r.metal_income
    from read_parquet(getvariable('screen_resources_file')) as r
    join teams as t using (team)
    where t.ally_team = getvariable('screen_ally')
      and r.frame between getvariable('screen_checkpoint_frame')
                          - getvariable('income_window_frames')
                      and getvariable('screen_checkpoint_frame')
                          + getvariable('income_window_frames')
),
per_frame as (
    select
        frame,
        count(*)::bigint as row_count,
        count(distinct team)::bigint as distinct_teams,
        count(distinct team) filter (
            where metal_income is not null and isfinite(metal_income::double)
        )::bigint as valid_teams,
        count(*) filter (where metal_income is null)::bigint as null_rows,
        (count(*) - count(distinct team))::bigint as duplicate_rows,
        coalesce(
            bool_or(metal_income is not null and not isfinite(metal_income::double)),
            false
        ) as bad_income,
        sum(metal_income::double) filter (
            where metal_income is not null and isfinite(metal_income::double)
        ) as side_income
    from raw_rows
    group by frame
),
with_gaps as (
    select
        *,
        frame - lag(frame) over (order by frame) as frame_gap
    from per_frame
)
select
    avg(side_income) filter (
        where row_count = getvariable('screen_expected_seats')
          and distinct_teams = getvariable('screen_expected_seats')
          and valid_teams = getvariable('screen_expected_seats')
          and null_rows = 0
    ) as avg_complete_income,
    count(*) filter (
        where row_count = getvariable('screen_expected_seats')
          and distinct_teams = getvariable('screen_expected_seats')
          and valid_teams = getvariable('screen_expected_seats')
          and null_rows = 0
    )::bigint as complete_frames,
    count(*) filter (
        where distinct_teams < getvariable('screen_expected_seats')
           or valid_teams < getvariable('screen_expected_seats')
           or null_rows > 0
    )::bigint as incomplete_frames,
    count(*) filter (where duplicate_rows > 0)::bigint as duplicate_frames,
    count(*) filter (where frame % getvariable('screen_cadence') != 0)::bigint as off_cadence_frames,
    min(frame)::bigint as min_frame,
    max(frame)::bigint as max_frame,
    min(frame_gap)::bigint as min_gap,
    max(frame_gap)::bigint as max_gap,
    coalesce(bool_or(bad_income), false) as bad_income
from with_gaps;
