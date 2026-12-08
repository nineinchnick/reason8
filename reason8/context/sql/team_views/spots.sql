-- The stretches of frames a viewer takes a metal spot to be someone's: an extractor
-- within `spot_radius` of the spot's middle is on it, where it was created. The viewer's
-- own extractor and an ally's count while they live, an enemy's from when the viewer's
-- ally team first had that extractor's life in sight. States: 1 own, 2 ally, 3 enemy.
create or replace temp table spot_claims as
with extractors as (
    select life.*
    from lives as life
    join unit_types on unit_types.type = life.type
    where unit_types.is_extractor
),

-- when each ally team first had each enemy life in sight
first_sights as (
    select
        match_id,
        viewer_ally_team as ally_team,
        unit_id,
        from_frame,
        min(seen_from) as first_frame
    from enemy_sightings
    where in_sight
    group by all
),

claims as (
    select
        viewer.match_id,
        viewer.team as viewer_team,
        if(extractor.team = viewer.team, 1, 2) as state,
        extractor.created_x,
        extractor.created_z,
        extractor.from_frame,
        extractor.until_frame
    from teams as viewer
    join extractors as extractor
        on extractor.match_id = viewer.match_id
        and extractor.ally_team = viewer.ally_team
    union all
    select
        viewer.match_id,
        viewer.team as viewer_team,
        3 as state,
        extractor.created_x,
        extractor.created_z,
        greatest(extractor.from_frame, first_sights.first_frame) as from_frame,
        extractor.until_frame
    from teams as viewer
    join extractors as extractor
        on extractor.match_id = viewer.match_id
        and extractor.ally_team <> viewer.ally_team
        and extractor.ally_team >= 0
    join first_sights
        on first_sights.match_id = extractor.match_id
        and first_sights.ally_team = viewer.ally_team
        and first_sights.unit_id = extractor.unit_id
        and first_sights.from_frame = extractor.from_frame
)

select
    claims.match_id,
    claims.viewer_team,
    claims.state,
    claims.from_frame,
    claims.until_frame,
    spots.spot_index
from claims
join spots
    on spots.match_id = claims.match_id
    and (claims.created_x - spots.x) * (claims.created_x - spots.x)
    + (claims.created_z - spots.z) * (claims.created_z - spots.z)
    <= getvariable('spot_radius_squared')
where claims.from_frame < claims.until_frame;

-- The metal spots of a team's view that someone has (`TeamView.spots`): the viewer's own
-- before an ally's before an enemy's. A spot without a row is free.
create or replace temp table view_spots as
select
    moments.match_id,
    moments.frame,
    moments.team,
    claim.spot_index,
    min(claim.state)::tinyint as state
from moments
join spot_claims as claim
    on claim.match_id = moments.match_id
    and claim.viewer_team = moments.team
    and claim.from_frame <= moments.frame
    and claim.until_frame > moments.frame
group by all;
