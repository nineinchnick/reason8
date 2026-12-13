-- An old observation from outside the current sighting can reveal a hidden
-- position. Wait for a sample after the enemy enters sight. For buildings
-- the site is known as soon as the player sees them.
create or replace temp table contact as
with visible as (
    select
        moment.team as player_slot, moment.frame as observed,
        sighting.unit_id, sighting.seen_from, life.moves, life.created_x, life.created_z
    from moments as moment
    join enemy_sightings as sighting
        on sighting.match_id = moment.match_id
        and sighting.viewer_ally_team = moment.ally_team
        and sighting.in_sight
        and moment.frame >= sighting.seen_from and moment.frame < sighting.seen_until
    join lives as life on life.match_id = sighting.match_id
        and life.unit_id = sighting.unit_id and life.from_frame = sighting.from_frame
)
select
    visible.player_slot, observed + 1 as frame, visible.unit_id, seen_from,
    if(moves, point.x, created_x) as x, if(moves, point.z, created_z) as z
from visible
asof left join positions as point
    on point.unit_id = visible.unit_id and point.frame <= visible.observed
where not moves or point.frame >= seen_from;

-- A group can have many units close to the same enemy. Count each enemy
-- once for that group, using its distance from the closest group member.
with distances as (
    select
        candidate.player_slot, candidate.step_index, candidate.repeat, enemy.unit_id,
        candidate.frame - enemy.seen_from <= getvariable('second') as newly_seen,
        min((candidate.x - enemy.x)^2 + (candidate.z - enemy.z)^2) as squared
    from candidates as candidate
    left join contact as enemy using (player_slot, frame)
    group by all
), summaries as (
    select
        player_slot, step_index, repeat,
        sqrt(min(squared)) as nearest,
        sqrt(min(squared) filter (newly_seen)) as newest_near,
        count(*) filter (squared <= getvariable('radius')^2) as nearby,
        count(*) filter (newly_seen and squared <= getvariable('radius')^2) as new_nearby
    from distances
    group by all
), groups as (
    select player_slot, step_index,
        max(nearest) filter (repeat = 1) as previous_distance,
        max(nearest) filter (repeat = 0) as other_distance,
        max(newest_near) filter (repeat = 1) as previous_new_distance,
        max(newest_near) filter (repeat = 0) as other_new_distance,
        max(nearby) filter (repeat = 1) as previous_nearby,
        max(nearby) filter (repeat = 0) as other_nearby,
        max(new_nearby) filter (repeat = 1) as previous_new_nearby,
        max(new_nearby) filter (repeat = 0) as other_new_nearby
    from summaries
    group by player_slot, step_index
)
select *,
    previous_distance - other_distance as distance_difference,
    previous_new_distance - other_new_distance as new_distance_difference
from groups
order by player_slot, step_index;
