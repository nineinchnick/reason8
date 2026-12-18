-- The check of ``extractor_income`` on the games: the step in a team's metal income when
-- one of its extractors is finished or destroyed, from ``lives``, ``ownership`` and
-- ``resources`` (team, frame, metal_income), beside the income the extractor is given.
-- Only changes with no other extractor of the team finished, destroyed or given within
-- `quiet_frames` are measured: those that come together cannot be told apart.
create or replace temp table extractor_changes as
with extractor_owner as (
    select owner.*, life.finished_frame, life.end_frame, life.ended
    from ownership as owner
    join lives as life using (unit_id, life)
    join unit_kinds as kind on kind.unit_def = owner.unit_def
    where kind.kind = 'extractor'
)
select team, finished_frame as frame, unit_id, life, unit_def, 1 as change
from extractor_owner
where finished_frame between from_frame and until_frame
union all
select team, end_frame, unit_id, life, unit_def, -1
from extractor_owner
where ended = 'destroyed' and until_frame = end_frame and finished_frame < end_frame
union all
select team, from_frame, unit_id, life, unit_def, 0
from extractor_owner
where started_by = 'given'
union all
select from_team, from_frame, unit_id, life, unit_def, 0
from extractor_owner
where started_by = 'given';

create or replace temp table extractor_steps as
with isolated as (
    select change.*
    from extractor_changes as change
    where change.change <> 0
        and not exists (
            select 1
            from extractor_changes as other
            where other.team = change.team
                and other.unit_id <> change.unit_id
                and abs(other.frame - change.frame) <= getvariable('quiet_frames')
        )
),
income as (
    select
        change.team,
        change.frame,
        change.unit_id,
        change.life,
        change.unit_def,
        change.change,
        avg(resource.metal_income) filter (where resource.frame < change.frame) as before,
        avg(resource.metal_income) filter (where resource.frame > change.frame) as after
    from isolated as change
    join resources as resource
        on resource.team = change.team
        and resource.frame between change.frame - getvariable('step_frames')
            and change.frame + getvariable('step_frames')
    group by all
)
select
    income.*,
    (income.after - income.before) * income.change as metal_per_second,
    given.metal_per_second as given_metal_per_second,
    given.measured_as
from income
left join extractor_income as given using (unit_id, life)
where income.before is not null and income.after is not null;
