-- The stretches an ally team has each enemy in sight or on radar: every stretch of sight
-- cut to the life of the unit it shows, when that life is an enemy's. An ally team's
-- sight lines are mostly of its own units, so this leaves a small part of them.
create or replace temp table enemy_sightings as
select
    sight_lines.match_id,
    sight_lines.ally_team as viewer_ally_team,
    sight_lines.in_sight,
    greatest(sight_lines.from_frame, life.from_frame) as seen_from,
    least(sight_lines.until_frame, life.until_frame) as seen_until,
    life.unit_id,
    life.from_frame
from sight_lines
join lives as life
    on life.match_id = sight_lines.match_id
    and life.unit_id = sight_lines.unit_id
    and life.from_frame < sight_lines.until_frame
    and life.until_frame > sight_lines.from_frame
where life.ally_team <> sight_lines.ally_team and life.ally_team >= 0;

-- The enemies in every moment's view: those with a stretch of sight or radar open at the
-- moment, in sight if any of the stretches is of sight.
create or replace temp table enemies_in_view as
select
    moments.match_id,
    moments.frame,
    moments.team as viewer_team,
    'enemy' as side,
    bool_or(sighting.in_sight) as in_sight,
    sighting.unit_id,
    sighting.from_frame
from moments
join enemy_sightings as sighting
    on sighting.match_id = moments.match_id
    and sighting.viewer_ally_team = moments.ally_team
    and sighting.seen_from <= moments.frame
    and sighting.seen_until > moments.frame
group by all;
