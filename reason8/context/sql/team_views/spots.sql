-- The stretches of frames a viewer takes a metal spot to be someone's: an extractor
-- within `spot_radius` of the spot's middle is on it, where it was created. The viewer's
-- own extractor and an ally's count while they live, an enemy's from when the viewer's
-- ally team first saw it until the team knows it is gone. States: 1 own, 2 ally, 3 enemy.
create or replace temp table spot_claims as
with extractors as (
    select life.*
    from lives as life
    join unit_types on unit_types.type = life.type
    where unit_types.is_extractor
),

-- A gift between enemies starts another owner's row, but the same building stands.
-- The first row without a successor at its end gives the physical end frame.
ownership as (
    select
        *,
        lead(from_frame) over (
            partition by match_id, unit_id, ally_team order by from_frame
        ) as next_from
    from extractors
),

buildings as (
    select
        *,
        min(until_frame) filter (until_frame is distinct from next_from) over (
            partition by match_id, unit_id, ally_team order by from_frame
            rows between current row and unbounded following
        ) as end_frame
    from ownership
),

-- A sight or radar line that includes the destruction frame ends a frame later.
-- Use the uncut lines here: enemy_sightings clips them to the owner's lifetime.
seen_extractors as (
    select
        building.match_id,
        line.ally_team,
        building.unit_id,
        building.created_x,
        building.created_z,
        building.from_frame,
        building.until_frame,
        building.end_frame,
        min(greatest(line.from_frame, building.from_frame)) filter (
            line.in_sight and line.from_frame < building.until_frame
        ) as first_seen,
        max(line.until_frame) filter (line.in_sight and line.from_frame < building.end_frame)
            as last_seen,
        bool_or(line.from_frame <= building.end_frame and line.until_frame > building.end_frame)
            as end_seen,
        min(line.from_frame) filter (line.in_sight and line.from_frame > building.end_frame)
            as seen_again
    from buildings as building
    join sight_lines as line
        on line.match_id = building.match_id
        and line.unit_id = building.unit_id
        and line.ally_team <> building.ally_team
        and line.until_frame > building.from_frame
    where building.ally_team >= 0
    group by all
    having first_seen is not null
),

-- The live player first checks a missing extractor's place at least one snapshot after it left
-- sight. The replay grid samples the centre of a larger square, so the square
-- alone cannot contradict an extractor that still stands.
samples as (
    select
        extractor.match_id,
        extractor.ally_team,
        extractor.unit_id,
        extractor.from_frame,
        coverage.frame,
        coverage.los,
        (
            floor(extractor.created_z / coverage.cell) * coverage.columns
            + floor(extractor.created_x / coverage.cell)
        )::integer as square
    from seen_extractors as extractor
    join coverage
        on coverage.match_id = extractor.match_id
        and coverage.ally_team = extractor.ally_team
        and coverage.frame >= extractor.end_frame
        and coverage.frame - getvariable('snapshot_frames') >= extractor.last_seen
    where not extractor.end_seen
),

seen_empty as (
    select match_id, ally_team, unit_id, from_frame, min(frame) as empty_frame
    from samples
    where square >= 0 and square < 4 * length(los)
        and ((instr('0123456789abcdef', lower(substr(los, square // 4 + 1, 1))) - 1)
            >> (3 - square % 4)) & 1 = 1
    group by all
),

covered as (
    select distinct match_id, ally_team from coverage
),

remembered as (
    select
        extractor.*,
        case
            when covered.match_id is null then extractor.until_frame
            when extractor.end_seen then extractor.end_frame
            else least(
                seen_empty.empty_frame, extractor.seen_again, friendly.from_frame,
                getvariable('never_frame')
            )
        end as remembered_until
    from seen_extractors as extractor
    left join covered using (match_id, ally_team)
    left join seen_empty using (match_id, ally_team, unit_id, from_frame)
    -- A capture or a friendly unit with a reused id replaces the old memory.
    asof left join lives as friendly
        on friendly.match_id = extractor.match_id
        and friendly.ally_team = extractor.ally_team
        and friendly.unit_id = extractor.unit_id
        and friendly.from_frame >= extractor.end_frame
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
        extractor.first_seen as from_frame,
        extractor.remembered_until as until_frame
    from teams as viewer
    join remembered as extractor
        on extractor.match_id = viewer.match_id
        and extractor.ally_team = viewer.ally_team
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
