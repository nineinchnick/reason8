-- The enemy an ally team remembers (`ArmyView.remembered`): the units it saw before and
-- does not see now. What it remembers of a unit changes only when a stretch of sight
-- ends or begins, so the memory is worked out once per ally team as stretches of frames,
-- and the moments are joined to the stretches they fall in.

-- The frames at which stretches of sight or radar of a unit end, with the latest end and
-- the earliest beginning of the stretches that end there.
create or replace temp table sight_endings as
select
    match_id,
    ally_team,
    unit_id,
    greatest(from_frame, until_frame) as ended_frame,
    max(until_frame) as latest_until,
    min(from_frame) as earliest_from
from sight_lines
group by all;

-- The stretches a unit is out of sight and radar after having been seen: from an ending
-- until the next ending, or until a stretch that ends later begins, whichever is first.
-- The unit was last seen at the latest end so far.
create or replace temp table unseen_stretches as
with endings as (
    select
        match_id,
        ally_team,
        unit_id,
        ended_frame as unseen_from,
        max(latest_until) over (
            endings_of_unit rows between unbounded preceding and current row
        ) as last_seen_frame,
        lead(ended_frame) over endings_of_unit as next_ending,
        min(earliest_from) over (
            endings_of_unit rows between 1 following and unbounded following
        ) as next_beginning
    from sight_endings
    window endings_of_unit as (
        partition by match_id, ally_team, unit_id order by ended_frame
    )
)

select
    match_id,
    ally_team,
    unit_id,
    unseen_from,
    coalesce(least(next_ending, next_beginning), getvariable('never_frame')) as unseen_until,
    last_seen_frame
from endings
where unseen_from < coalesce(least(next_ending, next_beginning), getvariable('never_frame'));

-- Which of the ally team's stretches of sight (not radar) end at a frame, and since when
-- the team knows: a unit last seen at such an end was last seen in sight.
create or replace temp table sight_ends_in_sight as
select match_id, ally_team, unit_id, until_frame, min(from_frame) as known_from
from sight_lines
where in_sight
group by all;

-- When an ally team first had each enemy life in sight: from then it knows the unit's type.
create or replace temp table first_sightings as
select
    match_id,
    viewer_ally_team as ally_team,
    unit_id,
    from_frame,
    min(seen_from) as first_sighted_frame
from enemy_sightings
where in_sight
group by all;

-- The unseen units with the life they had when last seen, an enemy's and not over before
-- then, and where they were last seen: a unit that moves at its latest place or position
-- up to then, a structure where it was created.
create or replace temp table unseen_enemies as
with with_life as (
    select
        stretch.*,
        life.from_frame,
        life.until_frame,
        life.type,
        life.class_index,
        life.moves,
        life.created_x,
        life.created_z
    from unseen_stretches as stretch
    asof join lives as life
        on life.match_id = stretch.match_id
        and life.unit_id = stretch.unit_id
        and life.from_frame < stretch.last_seen_frame
    where life.until_frame >= stretch.last_seen_frame
        and life.ally_team <> stretch.ally_team
)

select
    unit.match_id,
    unit.ally_team,
    unit.unit_id,
    unit.unseen_from,
    unit.unseen_until,
    unit.last_seen_frame,
    unit.from_frame,
    unit.until_frame,
    unit.type,
    unit.class_index,
    unit.moves,
    unit.created_x,
    unit.created_z,
    if(unit.moves and line.frame >= unit.from_frame, line.x, unit.created_x)::float as x,
    if(unit.moves and line.frame >= unit.from_frame, line.z, unit.created_z)::float as z
from with_life as unit
asof left join moving_states as line
    on line.match_id = unit.match_id
    and line.unit_id = unit.unit_id
    and line.frame <= unit.last_seen_frame;

-- The lives of structures that stand under water (`submerged_structures`), and the
-- squares the team has on radar at each sample of the coverage grid (`coverage_sonar`),
-- which is sampled near the ground and so under water gives sonar. A caller that has
-- neither leaves them empty, and every structure is seen gone by sight alone.
create temp table if not exists submerged_structures (
    match_id bigint, unit_id integer, from_frame integer
);
create temp table if not exists coverage_sonar (
    match_id bigint, ally_team smallint, frame integer, radar varchar
);

-- When an ally team learns that a structure it remembers is gone: the first time after
-- the structure's end that the team has its square of the coverage grid in sight, and
-- for a structure under water on sonar too, as the engine shows one there only with
-- sonar. A sample of the grid has a bit per square, row by row, four to a hexadecimal
-- digit.
create or replace temp table structures_seen_gone as
with dead_structures as (
    select distinct
        unit.match_id,
        unit.ally_team,
        unit.unit_id,
        unit.until_frame,
        unit.created_x,
        unit.created_z,
        submerged.unit_id is not null as under_water
    from unseen_enemies as unit
    left join submerged_structures as submerged
        on submerged.match_id = unit.match_id
        and submerged.unit_id = unit.unit_id
        and submerged.from_frame = unit.from_frame
    where not unit.moves and unit.until_frame < getvariable('never_frame')
),

samples as (
    select
        structure.match_id,
        structure.ally_team,
        structure.unit_id,
        structure.until_frame,
        coverage.frame,
        coverage.los,
        if(structure.under_water, sonar.radar, null) as sonar,
        (
            floor(structure.created_z / coverage.cell) * coverage.columns
            + floor(structure.created_x / coverage.cell)
        )::integer as square
    from dead_structures as structure
    join coverage
        on coverage.match_id = structure.match_id
        and coverage.ally_team = structure.ally_team
        and coverage.frame > structure.until_frame
    left join coverage_sonar as sonar
        on structure.under_water
        and sonar.match_id = coverage.match_id
        and sonar.ally_team = coverage.ally_team
        and sonar.frame = coverage.frame
    where not structure.under_water or sonar.radar is not null
),

square_digits as (
    select
        *,
        instr('0123456789abcdef', lower(substr(los, square // 4 + 1, 1))) - 1 as digit,
        coalesce(instr('0123456789abcdef', lower(substr(sonar, square // 4 + 1, 1))) - 1, 15)
            as sonar_digit
    from samples
    where square >= 0 and square < 4 * length(los)
)

select match_id, ally_team, unit_id, until_frame, min(frame) as seen_gone_frame
from square_digits
where (digit >> (3 - square % 4)) & 1 = 1 and (sonar_digit >> (3 - square % 4)) & 1 = 1
group by all;

-- The stretches an ally team remembers each enemy: a unit that moves for
-- `remember_mobile_frames` after it was last seen, a structure until the team sees that
-- it is gone. Only a structure the team had in sight is known to stand: one seen on
-- radar only is a blip, remembered as long as a unit that moves.
create or replace temp table remembered_stretches as
select
    unit.match_id,
    unit.ally_team,
    unit.unit_id,
    unit.unseen_from as remembered_from,
    least(
        unit.unseen_until,
        if(
            unit.moves or not known_to_stand,
            unit.last_seen_frame + getvariable('remember_mobile_frames') + 1,
            null
        ),
        if(known_to_stand, seen_gone.seen_gone_frame, null)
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
    and first_sightings.from_frame = unit.from_frame
left join sight_ends_in_sight
    on sight_ends_in_sight.match_id = unit.match_id
    and sight_ends_in_sight.ally_team = unit.ally_team
    and sight_ends_in_sight.unit_id = unit.unit_id
    and sight_ends_in_sight.until_frame = unit.last_seen_frame,
lateral (
    select
        not unit.moves
        and coalesce(first_sightings.first_sighted_frame <= unit.last_seen_frame, false)
        as known_to_stand
);

-- The remembered enemies of every moment. The team knows the type of a unit it once had
-- in sight, and that it stands still. A unit last seen on radar only is remembered where
-- radar showed it, but a structure once in sight stays where it stood then: the engine keeps
-- showing a player its place, without radar's error.
create or replace temp table view_remembered as
with remembered as (
    select
        moments.match_id,
        moments.frame,
        moments.team,
        unit.* exclude (match_id),
        coalesce(unit.first_sighted_frame <= moments.frame, false) as once_in_sight,
        coalesce(unit.last_seen_in_sight_from <= moments.frame, false) as last_seen_in_sight,
        last_seen_in_sight or (once_in_sight and not unit.moves) as place_known,
        radar_error(unit.unit_id, unit.last_seen_frame) as error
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
    if(place_known, x, x + error.x) as x,
    if(place_known, z, z + error.z) as z,
    (frame - last_seen_frame)::integer as age,
    moves or not once_in_sight as moves
from remembered;
