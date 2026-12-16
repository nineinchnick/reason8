-- What a team remembers besides what it sees, for every moment: its own structures it
-- lost in the `lost_frames` before the moment, with their type, place and how long ago,
-- and the level of the extractors on each metal spot its ally team holds. They run after
-- the views of the team (`reason8.context.team_views_sql`) and the remembered enemies
-- (``army_views/remembered.sql``), from ``lives``, ``moments`` and ``spots``.

-- A structure is lost when it is destroyed, not when it is given away or reclaimed by
-- its own side; one destroyed before it was finished was never there to lose.
create or replace temp table view_lost as
select
    moments.match_id,
    moments.frame,
    moments.team,
    life.unit_id,
    life.type,
    life.created_x as x,
    life.created_z as z,
    (moments.frame - life.until_frame)::integer as age
from moments
join lives as life
    on life.match_id = moments.match_id
    and life.team = moments.team
    and not life.moves
    and life.finished_frame < life.until_frame
    and life.until_frame <= moments.frame
    and life.until_frame > moments.frame - getvariable('lost_frames')
join destroyed_units as destroyed
    on destroyed.match_id = life.match_id
    and destroyed.unit_id = life.unit_id
    and destroyed.frame = life.until_frame
where not destroyed.reclaimed;

-- The highest level of the ally team's extractors, finished or not, within `spot_radius`
-- of each spot's middle where they were created: a spot without a row has none.
create or replace temp table view_spot_levels as
with extractors as (
    select life.*, levels.level
    from lives as life
    join extractor_levels as levels on levels.type = life.type
)

select
    moments.match_id,
    moments.frame,
    moments.team,
    spots.spot_index,
    max(extractor.level)::tinyint as level
from moments
join extractors as extractor
    on extractor.match_id = moments.match_id
    and extractor.ally_team = moments.ally_team
    and extractor.from_frame <= moments.frame
    and extractor.until_frame > moments.frame
join spots
    on spots.match_id = extractor.match_id
    and (extractor.created_x - spots.x) * (extractor.created_x - spots.x)
    + (extractor.created_z - spots.z) * (extractor.created_z - spots.z)
    <= getvariable('spot_radius_squared')
group by all;

-- The enemy structures the team remembers and does not see now, with a known type.
create or replace temp table view_remembered_structures as
select match_id, frame, team, unit_id, type, x, z, age
from view_remembered
where not moves;
