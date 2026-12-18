-- The situation at each mission's start, for the baseline of what it alone
-- predicts, from ``missions``, ``mission_sends``, ``lives``, ``unit_places``, ``teams``,
-- ``starts`` (team, x, z),
-- ``unit_kinds`` (unit_def, kind, metal, static), the snapshots of the units that move
-- ``snapshots`` (frame, unit_id, unit_def, team, x, z, build_pct), the ``structures``
-- with their owners in turn (`00_ownership.sql`) and ``resources``. It is every unit,
-- not what the team saw: the baseline is a comparison for the score, never an input of
-- the player's choice.
--
-- ``situation_*`` columns do not depend on the mission's target, ``target_*`` columns do.
create or replace temp table mission_state as
with moment as (
    select mission.team, mission.mission, mission.target_x, mission.target_z, mission.start_frame,
        max(snapshot.frame) as frame
    from missions as mission
    join (select distinct frame from snapshots) as snapshot
        on snapshot.frame <= mission.start_frame
    group by all
),
placed as (
    select moment.team as viewer, moment.mission, moment.target_x, moment.target_z,
        snapshot.team, snapshot.unit_def, snapshot.x, snapshot.z
    from moment
    join snapshots as snapshot on snapshot.frame = moment.frame
    where coalesce(snapshot.build_pct, 100) >= 100
    union all
    select mission.team as viewer, mission.mission, mission.target_x, mission.target_z,
        structure.team, structure.unit_def, structure.x, structure.z
    from missions as mission
    join structures as structure
        on structure.from_frame <= mission.start_frame
        and structure.until_frame > mission.start_frame
),
standing as (
    select
        placed.viewer,
        placed.mission,
        placed.team = placed.viewer as own,
        unit_side.ally_team = viewer_side.ally_team as friendly,
        kind.kind,
        kind.metal,
        kind.kind = 'fighter' as army,
        kind.kind = 'extractor' as extractor,
        kind.static and kind.kind <> 'extractor' as structure,
        (placed.x - placed.target_x) ** 2 + (placed.z - placed.target_z) ** 2
            <= getvariable('contact_reach') ** 2 as near_target
    from placed
    join teams as unit_side on unit_side.team = placed.team
    join teams as viewer_side on viewer_side.team = placed.viewer
    join unit_kinds as kind using (unit_def)
),
counts as (
    select
        viewer as team,
        mission,
        coalesce(sum(metal) filter (where own and army), 0) as situation_own_army,
        coalesce(sum(metal) filter (where friendly and not own and army), 0)
            as situation_ally_army,
        coalesce(sum(metal) filter (where not friendly and army), 0) as situation_enemy_army,
        coalesce(sum(metal) filter (where own and structure), 0) as situation_own_structures,
        count(*) filter (where own and extractor) as situation_own_extractors,
        count(*) filter (where friendly and extractor) as situation_side_extractors,
        count(*) filter (where not friendly and extractor) as situation_enemy_extractors,
        coalesce(sum(metal) filter (where friendly and army and near_target), 0)
            as target_side_army,
        coalesce(sum(metal) filter (where not friendly and army and near_target), 0)
            as target_enemy_army,
        coalesce(sum(metal) filter (where not friendly and structure and near_target), 0)
            as target_enemy_structures,
        count(*) filter (where not friendly and extractor and near_target)
            as target_enemy_extractors,
        coalesce(sum(metal) filter (where friendly and structure and near_target), 0)
            as target_side_structures,
        count(*) filter (where friendly and extractor and near_target) as target_side_extractors
    from standing
    group by all
),
distances as (
    select
        mission.team,
        mission.mission,
        min(sqrt((start.x - mission.target_x) ** 2 + (start.z - mission.target_z) ** 2))
            filter (where start.team = mission.team) as target_from_own_start,
        min(sqrt((start.x - mission.target_x) ** 2 + (start.z - mission.target_z) ** 2))
            filter (where start_side.ally_team <> side.ally_team) as target_from_enemy_start
    from missions as mission
    join teams as side on side.team = mission.team
    join starts as start on true
    join teams as start_side on start_side.team = start.team
    group by all
),
-- the units sent by the decision that started the mission: later sends are not known yet
first_sent as (
    select
        sent.team,
        sent.mission,
        count(distinct sent.unit_id) as units_sent,
        coalesce(sum(kind.metal), 0) as metal_sent,
        median(
            sqrt((place.x - mission.target_x) ** 2 + (place.z - mission.target_z) ** 2)
        ) as distance_at_send
    from mission_sends as sent
    join missions as mission using (team, mission)
    join lives as life using (unit_id, life)
    left join unit_kinds as kind on kind.unit_def = life.unit_def
    asof left join unit_places as place
        on place.unit_id = sent.unit_id and place.frame <= sent.sent_frame
    where sent.sent_frame = mission.start_frame
    group by all
),
income as (
    select mission.team, mission.mission, resource.metal_income as situation_metal_income
    from missions as mission
    asof left join resources as resource
        on resource.team = mission.team and resource.frame <= mission.start_frame
)
select
    mission.team,
    mission.mission,
    mission.start_frame / getvariable('frames_per_second') / 60 as situation_minute,
    income.situation_metal_income,
    counts.* exclude (team, mission),
    distances.target_from_own_start,
    distances.target_from_enemy_start,
    sent.units_sent as target_units_sent,
    sent.metal_sent as target_metal_sent,
    sent.distance_at_send as target_distance_at_send
from missions as mission
left join counts using (team, mission)
left join distances using (team, mission)
left join income using (team, mission)
left join first_sent as sent using (team, mission);
