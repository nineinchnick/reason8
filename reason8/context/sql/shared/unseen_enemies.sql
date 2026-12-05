-- The enemy units an ally team saw before and does not see now, as stretches of frames
-- out of its sight and radar, each with where and when the team last saw the unit. What
-- the team knows of a unit changes only when a stretch of sight ends or begins, so this is
-- worked out once per ally team, and a view joins its moments to the stretches they fall
-- in: the army's memory (`ArmyView.remembered`) and the danger at a team's metal spots.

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

-- When an ally team first had each unit in sight: from then it knows the unit's type.
create or replace temp table first_sightings as
select match_id, ally_team, unit_id, min(from_frame) as first_sighted_frame
from sight_lines
where in_sight
group by all;

-- The unseen units with the life they had when last seen, an enemy's (Gaia's too, whose
-- ally team is -1) and not over before then, and where they were last seen: a unit that
-- moves at its latest place or position up to then, a structure where it was created.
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
        life.created_z,
        life.ally_team as owner_ally_team
    from unseen_stretches as stretch
    asof join lives as life
        on life.match_id = stretch.match_id
        and life.unit_id = stretch.unit_id
        and life.from_frame < stretch.last_seen_frame
    where life.until_frame >= stretch.last_seen_frame
        and life.ally_team <> stretch.ally_team
),

latest_lines as (
    select
        unit.*,
        if(place.frame >= unit.from_frame, place.frame, null) as place_frame,
        place.x as place_x,
        place.z as place_z,
        if(position.frame >= unit.from_frame, position.frame, null) as position_frame,
        position.x as position_x,
        position.z as position_z
    from with_life as unit
    asof left join places as place
        on place.match_id = unit.match_id
        and place.unit_id = unit.unit_id
        and place.frame <= unit.last_seen_frame
    asof left join positions as position
        on position.match_id = unit.match_id
        and position.unit_id = unit.unit_id
        and position.frame <= unit.last_seen_frame
),

placed as (
    select
        *,
        moves and (place_frame is not null or position_frame is not null) as was_placed,
        coalesce(position_frame, -1) > coalesce(place_frame, -1) as position_is_later
    from latest_lines
)

select
    match_id,
    ally_team,
    unit_id,
    unseen_from,
    unseen_until,
    last_seen_frame,
    until_frame,
    type,
    class_index,
    moves,
    created_x,
    created_z,
    owner_ally_team,
    case
        when not was_placed then created_x
        when position_is_later then position_x::float
        else place_x::float
    end as x,
    case
        when not was_placed then created_z
        when position_is_later then position_z::float
        else place_z::float
    end as z
from placed;
