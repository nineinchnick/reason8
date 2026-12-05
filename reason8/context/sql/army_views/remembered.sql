-- The enemy an ally team remembers (`ArmyView.remembered`): the units it saw before and
-- does not see now (`unseen_enemies`), mobile ones for a while and structures until it
-- sees that they are gone.

-- When an ally team learns that a structure it remembers is gone: the first time after
-- the structure's end that the team has its square of the coverage grid in sight. A
-- sample of the grid has a bit per square, row by row, four to a hexadecimal digit.
create or replace temp table structures_seen_gone as
with dead_structures as (
    select distinct match_id, ally_team, unit_id, until_frame, created_x, created_z
    from unseen_enemies
    where not moves and until_frame < getvariable('never_frame')
),

samples as (
    select
        structure.match_id,
        structure.ally_team,
        structure.unit_id,
        structure.until_frame,
        coverage.frame,
        coverage.los,
        (
            floor(structure.created_z / coverage.cell) * coverage.columns
            + floor(structure.created_x / coverage.cell)
        )::integer as square
    from dead_structures as structure
    join coverage
        on coverage.match_id = structure.match_id
        and coverage.ally_team = structure.ally_team
        and coverage.frame > structure.until_frame
),

square_digits as (
    select
        *,
        instr('0123456789abcdef', lower(substr(los, square // 4 + 1, 1))) - 1 as digit
    from samples
    where square >= 0 and square < 4 * length(los)
)

select match_id, ally_team, unit_id, until_frame, min(frame) as seen_gone_frame
from square_digits
where (digit >> (3 - square % 4)) & 1 = 1
group by all;

-- The stretches an ally team remembers each enemy: a unit that moves for
-- `remember_mobile_frames` after it was last seen, a structure until the team sees that
-- it is gone.
create or replace temp table remembered_stretches as
select
    unit.match_id,
    unit.ally_team,
    unit.unit_id,
    unit.unseen_from as remembered_from,
    least(
        unit.unseen_until,
        if(unit.moves, unit.last_seen_frame + getvariable('remember_mobile_frames') + 1, null),
        seen_gone.seen_gone_frame
    ) as remembered_until,
    unit.last_seen_frame,
    unit.type,
    unit.class_index,
    unit.moves,
    unit.x,
    unit.z,
    first_sightings.first_sighted_frame,
    sight_ends_in_sight.known_from as last_seen_in_sight_from
from unseen_enemies as unit
left join structures_seen_gone as seen_gone
    on not unit.moves
    and seen_gone.match_id = unit.match_id
    and seen_gone.ally_team = unit.ally_team
    and seen_gone.unit_id = unit.unit_id
    and seen_gone.until_frame = unit.until_frame
left join first_sightings
    on first_sightings.match_id = unit.match_id
    and first_sightings.ally_team = unit.ally_team
    and first_sightings.unit_id = unit.unit_id
left join sight_ends_in_sight
    on sight_ends_in_sight.match_id = unit.match_id
    and sight_ends_in_sight.ally_team = unit.ally_team
    and sight_ends_in_sight.unit_id = unit.unit_id
    and sight_ends_in_sight.until_frame = unit.last_seen_frame;

-- The remembered enemies of every moment. The team knows the type of a unit it once had
-- in sight, and that it stands still; a unit last seen on radar only is remembered where
-- radar showed it.
create or replace temp table view_remembered as
with remembered as (
    select
        moments.match_id,
        moments.frame,
        moments.team,
        unit.* exclude (match_id),
        coalesce(unit.first_sighted_frame <= moments.frame, false) as once_in_sight,
        coalesce(unit.last_seen_in_sight_from <= moments.frame, false) as last_seen_in_sight,
        radar_error(unit.unit_id, moments.frame) as error
    from moments
    join remembered_stretches as unit
        on unit.match_id = moments.match_id
        and unit.ally_team = moments.ally_team
        and unit.remembered_from <= moments.frame
        and unit.remembered_until > moments.frame
)

select
    match_id,
    frame,
    team,
    unit_id,
    if(once_in_sight, type, getvariable('radar_type')) as type,
    if(once_in_sight, class_index, -1)::smallint as class,
    if(last_seen_in_sight, x, x + error.x) as x,
    if(last_seen_in_sight, z, z + error.z) as z,
    (frame - last_seen_frame)::integer as age,
    moves or not once_in_sight as moves
from remembered;
