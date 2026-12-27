-- What else the player's team knew at each moment, per cell, beyond `06_cells.sql`: run
-- after it, after `remembered.sql` of the army views and `features.sql` of the team
-- views. One row per moment, cell and quantity (`name`), only where it is not zero, in
-- `knowledge_cells`; the moment's numbers for the whole map in `knowledge_globals`.
--
-- The groups of quantities, each switchable at training (`reason8.army.general`):
-- `structures`: buildings by kind (`kinds.building`) of the player, its allies, the enemy
-- in sight and the enemy remembered. `sight`: the share of the cell in the team's sight
-- and how long ago it was last in sight. `memory`: remembered enemy army and its age, the
-- enemy army in sight `past_frames` before, the enemy commanders where last seen.
-- `starts`: the enemy starts the team has not yet seen cleared.
-- `heading`: where the player's army is heading. `health`: how hurt the armies are,
-- their metal of the second tech level and up, the reach of enemy towers. `reach`: the
-- reach of enemy towers apart from those whose weapon strikes the whole map (Juno,
-- strategic missiles), and of those; `enemy_tower_reach` of `health` keeps both, as the
-- generals trained before it read it. `wrecks`:
-- metal in wrecks. `economy`: income and the largest enemy army seen so far.
-- The engine gives a player an enemy's type while the unit is in sight, and on radar
-- while contact is unbroken since a sighting; contact breaks when the unit is out of both,
-- and the next radar contact is a blip of no type. The army views keep the type for the
-- unit's whole life once in sight, so a remembered unit that moves keeps its type here only
-- when its last contact held a sighting. A structure keeps the type once seen, as a player
-- sees its ghost. Each contact: the overlapping or touching stretches of sight and radar.
create or replace temp table contacts as
with ordered as (
    select
        *,
        max(until_frame) over (
            unit_lines rows between unbounded preceding and 1 preceding
        ) as reached_before
    from sight_lines
    window unit_lines as (
        partition by match_id, ally_team, unit_id order by from_frame, until_frame
    )
),

numbered as (
    select
        *,
        sum(if(reached_before is null or from_frame > reached_before, 1, 0)) over (
            partition by match_id, ally_team, unit_id order by from_frame, until_frame
        ) as contact
    from ordered
)

select match_id, ally_team, unit_id, max(until_frame) as until_frame, bool_or(in_sight) as sighted
from numbered
group by match_id, ally_team, unit_id, contact;

-- A remembered unit was last seen at the end of its last contact (`remembered.sql`).
update view_remembered as remembered
set type = getvariable('radar_type'), class = -1
from moments, contacts
where moments.match_id = remembered.match_id
    and moments.frame = remembered.frame
    and moments.team = remembered.team
    and contacts.match_id = remembered.match_id
    and contacts.ally_team = moments.ally_team
    and contacts.unit_id = remembered.unit_id
    and contacts.until_frame = remembered.frame - remembered.age
    and remembered.moves
    and remembered.class >= 0
    and not contacts.sighted;

-- The lives with their kinds of buildings, tech levels and reach: `knowledge_lives` as the
-- unit's own side knows it, `shown_knowledge_lives` as an enemy does.
create or replace temp macro knowledge_of(lives_table, kinds_table) as table
select
    counted.*,
    kind.building,
    coalesce(kind.tech, 1) as tech,
    coalesce(kind.range, 0)::float as range,
    coalesce(kind.map_weapon, false) as map_weapon
from query_table(lives_table) as counted
join lives as life on life.unit_id = counted.unit_id and life.from_frame = counted.from_frame
join unit_types using (type)
left join query_table(kinds_table) as kind on kind.unit_def = unit_types.unit_def;

create or replace temp table knowledge_lives as from knowledge_of('general_lives', 'kinds');
create or replace temp table shown_knowledge_lives as
from knowledge_of('shown_lives', 'shown_kinds');

-- The kind of building and the metal of every type of a remembered enemy, as the engine
-- showed it.
create or replace temp table type_kinds as
select
    unit_types.type,
    kind.class,
    coalesce(kind.metal, 0)::float as metal,
    kind.building,
    coalesce(kind.range, 0)::float as range,
    coalesce(kind.map_weapon, false) as map_weapon,
    coalesce(kind.class in (select unnest(getvariable('army_classes'))) or kind.class = 'scout', false)
        as mobile_army
from unit_types
join shown_kinds as kind on kind.unit_def = unit_types.unit_def;

-- Buildings of the player's team, finished, where they were built.
create or replace temp table friendly_buildings as
select
    moment.team,
    moment.frame,
    life.team = moment.team as own,
    life.building,
    life.metal,
    cell_of(life.created_x, life.created_z) as cell
from moments as moment
join knowledge_lives as life
    on life.ally_team = moment.ally_team
    and life.available_frame <= moment.frame and life.until_frame > moment.frame
where not life.moves and life.building is not null;

-- The enemy's buildings in sight (as `enemy_structures` counts them, finished or not)
-- and those remembered: a remembered unit whose type the team never saw (a radar blip)
-- has no kind and counts as a blip.
create or replace temp table enemy_buildings as
select
    sighted.viewer_team as team,
    sighted.frame,
    true as in_sight,
    life.building,
    life.metal,
    cell_of(life.created_x, life.created_z) as cell,
    life.range,
    life.map_weapon,
    life.created_x as x,
    life.created_z as z
from enemies_in_view as sighted
join shown_knowledge_lives as life
    on life.unit_id = sighted.unit_id and life.from_frame = sighted.from_frame
where sighted.in_sight and not life.moves and life.building is not null
union all
select
    remembered.team,
    remembered.frame,
    false,
    kind.building,
    kind.metal,
    cell_of(remembered.x, remembered.z),
    kind.range,
    kind.map_weapon,
    remembered.x,
    remembered.z
from view_remembered as remembered
join type_kinds as kind on kind.type = remembered.type
where not remembered.moves and remembered.class >= 0 and kind.building is not null;

create or replace temp table structure_cells as
select team, frame, cell.cx, cell.cz, if(own, 'own', 'ally') || '_buildings_' || building as name,
    sum(metal) as value
from friendly_buildings
group by all
union all
select team, frame, cell.cx, cell.cz,
    if(in_sight, 'enemy_seen', 'enemy_remembered') || '_buildings_' || building, sum(metal)
from enemy_buildings
group by all
union all
select team, frame, cell_of(x, z).cx, cell_of(x, z).cz, 'enemy_remembered_blips', count(*)
from view_remembered
where class < 0
group by all;

-- The team's sight coverage (state table `coverage`) by square: a bit per square, row
-- by row, four to a hexadecimal digit, a sample every few seconds.
create or replace temp table coverage_squares as
with digits as (
    select
        coverage.ally_team,
        coverage.frame,
        coverage.cell as square_size,
        coverage.columns,
        digit.index as digit_index,
        instr('0123456789abcdef', lower(substr(coverage.los, digit.index + 1, 1))) - 1 as digit
    from coverage
    cross join lateral (select unnest(range(length(coverage.los))) as index) as digit
    where coverage.frame <= getvariable('end_frame')
),
squares as (
    select
        ally_team,
        frame,
        square_size,
        columns,
        digit_index * 4 + bit.offset as square,
        (digit >> (3 - bit.offset)) & 1 = 1 as seen
    from digits
    cross join (select unnest(range(4)) as offset) as bit
)

select
    ally_team,
    frame,
    seen,
    max(if(seen, frame, null)) over (
        partition by ally_team, square order by frame
        rows between unbounded preceding and current row
    ) as last_seen_frame,
    (square % columns + 0.5) * square_size as x,
    (square // columns + 0.5) * square_size as z,
    cell_of((square % columns + 0.5) * square_size, (square // columns + 0.5) * square_size)
        as cell
from squares
where square // columns < ceil(getvariable('rows') * getvariable('cell') / square_size);

-- Per coverage sample and cell: the share in sight, and how long ago the cell was last
-- in sight on average over its squares, up to `unseen_frames` (never: that long).
create or replace temp table coverage_cells as
select
    ally_team,
    frame,
    cell.cx,
    cell.cz,
    avg(seen::integer) as in_sight,
    avg(least(coalesce(frame - last_seen_frame, getvariable('unseen_frames')), getvariable('unseen_frames')))
        / getvariable('unseen_frames') as unseen_age
from coverage_squares
group by all;

-- The sample each moment sees: the last one up to it.
create or replace temp table sight_cells as
with sampled as (
    select moment.team, moment.frame, moment.ally_team, max(sample.frame) as sample_frame
    from moments as moment
    join (select distinct ally_team, frame from coverage_cells) as sample
        on sample.ally_team = moment.ally_team and sample.frame <= moment.frame
    group by all
)

unpivot (
    select sampled.team, sampled.frame, cell.cx, cell.cz, cell.in_sight, cell.unseen_age
    from sampled
    join coverage_cells as cell
        on cell.ally_team = sampled.ally_team and cell.frame = sampled.sample_frame
) on in_sight, unseen_age into name name value value;

-- The enemy's mobile army the team remembers, with how long ago it was last seen.
create or replace temp table memory_cells as
with remembered as (
    select remembered.team, remembered.frame, kind.metal, remembered.age,
        cell_of(remembered.x, remembered.z) as cell
    from view_remembered as remembered
    join type_kinds as kind on kind.type = remembered.type
    where remembered.moves and remembered.class >= 0 and kind.mobile_army
)

unpivot (
    select team, frame, cell.cx, cell.cz,
        sum(metal) as enemy_remembered_army,
        sum(metal * age) / sum(metal) / getvariable('remember_mobile_frames')
            as enemy_remembered_age
    from remembered
    group by all
) on enemy_remembered_army, enemy_remembered_age into name name value value;

-- The enemy army in sight `past_frames` before the moment, counted as `enemy_army` is.
create or replace temp table past_enemy_cells as
with past as (
    select distinct moment.team, moment.ally_team, moment.frame, sighting.unit_id, sighting.from_frame,
        moment.frame - getvariable('past_frames') as past_frame
    from moments as moment
    join enemy_sightings as sighting
        on sighting.viewer_ally_team = moment.ally_team and sighting.in_sight
        and sighting.seen_from <= moment.frame - getvariable('past_frames')
        and sighting.seen_until > moment.frame - getvariable('past_frames')
),
placed as (
    select
        past.team,
        past.frame,
        life.metal,
        cell_of(
            placed_coordinate(position.frame, position.x, life.from_frame, life.created_x),
            placed_coordinate(position.frame, position.z, life.from_frame, life.created_z)
        ) as cell
    from past
    join shown_lives as life
        on life.unit_id = past.unit_id and life.from_frame = past.from_frame
        and (life.is_army or life.is_scout)
    asof left join enemy_positions as position
        on position.unit_id = past.unit_id and position.from_frame = past.from_frame
        and position.ally_team = past.ally_team and position.in_sight
        and position.frame <= past.past_frame
)

select team, frame, cell.cx, cell.cz, 'enemy_army_before' as name, sum(metal) as value
from placed
group by all;

-- The enemy commanders each ally team knows the end of, and when. The engine tells a
-- destruction to those who have the unit in sight or on radar as it is destroyed. A stretch
-- of sight the destruction ends lasts until the frame after it (`sight_rows` in
-- `reason8.context.entities`), so one that ends in its frame is one the unit left before
-- it was destroyed: nobody told that team. As in the library (`EnemySightings::Gone`), the
-- end counts for a commander in sight up to the frame before at least, not for one long on
-- radar only. An id that becomes a unit of the team's side is no enemy commander's any
-- more, whatever the unit: the commander was given to it, or died unseen and the engine
-- gave its id to a new unit. One given among the enemy lives on, and nobody tells the team.
create or replace temp table commander_ends as
select sight.ally_team, life.unit_id, life.until_frame as frame
from shown_lives as life
join sight_lines as sight
    on sight.unit_id = life.unit_id
    and sight.ally_team <> life.ally_team
    and sight.from_frame <= life.until_frame
    and sight.until_frame >= life.until_frame - 1
anti join shown_lives as next_owner
    on next_owner.unit_id = life.unit_id and next_owner.from_frame = life.until_frame
where life.class = 'commander'
group by all
having bool_or(sight.in_sight) and bool_or(sight.until_frame > life.until_frame)
union
select ally_team, unit_id, from_frame
from shown_lives;

-- Enemy commanders, and decoys shown as them, where the team last had them in sight, weighed 1 when in sight and
-- less the longer ago: 1 / (1 + minutes). As in the library, the team keeps one sighting of
-- a unit, the newest, whoever of the enemy owned it then, and forgets it once it knows the
-- unit's end (`commander_ends`).
create or replace temp table commander_cells as
with sightings as (
    select
        moment.team,
        moment.ally_team,
        moment.frame,
        life.unit_id,
        life.from_frame,
        max(least(sighting.seen_until, moment.frame)) as last_seen_frame,
        max(sighting.seen_until) as seen_until
    from moments as moment
    join enemy_sightings as sighting
        on sighting.viewer_ally_team = moment.ally_team and sighting.in_sight
        and sighting.seen_from <= moment.frame
    join shown_lives as life
        on life.unit_id = sighting.unit_id and life.from_frame = sighting.from_frame
        and life.class = 'commander'
    group by moment.team, moment.ally_team, moment.frame, life.unit_id, life.from_frame
    qualify row_number() over (
        partition by moment.team, moment.frame, life.unit_id order by life.from_frame desc
    ) = 1
),
known as (
    select sightings.*
    from sightings
    anti join commander_ends as ended
        on ended.ally_team = sightings.ally_team
        and ended.unit_id = sightings.unit_id
        and ended.frame between sightings.last_seen_frame and sightings.frame
),
placed as (
    select
        known.team,
        known.frame,
        known.frame - known.last_seen_frame as age,
        cell_of(
            placed_coordinate(position.frame, position.x, life.from_frame, life.created_x),
            placed_coordinate(position.frame, position.z, life.from_frame, life.created_z)
        ) as cell
    from known
    join general_lives as life
        on life.unit_id = known.unit_id and life.from_frame = known.from_frame
    asof left join enemy_positions as position
        on position.unit_id = known.unit_id and position.from_frame = known.from_frame
        and position.ally_team = known.ally_team and position.in_sight
        and position.frame <= least(known.frame, known.seen_until - 1)
)

select team, frame, cell.cx, cell.cz, 'enemy_commanders' as name,
    sum(1 / (1 + age / (60 * 30))) as value
from placed
group by all;

-- Where the player's army is heading: each unit's metal at the last place in its order
-- queue (`queue_ends`, the queue as it stands at the moment). Units without a place in
-- their queue count nowhere.
create or replace temp table heading_cells as
with heading as (
    select moment.team, moment.frame, life.metal, cell_of(queue.end_x, queue.end_z) as cell
    from moments as moment
    join general_lives as life
        on life.team = moment.team and life.is_army
        and life.available_frame <= moment.frame and life.until_frame > moment.frame
    asof join queue_ends as queue
        on queue.unit_id = life.unit_id and queue.frame <= moment.frame
    where queue.frame >= life.from_frame and queue.end_x is not null
)

select team, frame, cell.cx, cell.cz, 'own_heading' as name, sum(metal) as value
from heading
group by all;

-- How hurt the player's army and the enemy army in sight are (the share of their
-- metal's health missing), and their metal of the second tech level and up.
create or replace temp table army_health as
select
    moment.team,
    moment.frame,
    'own' as side,
    life.metal,
    life.tech,
    coalesce(if(position.frame >= life.from_frame, position.health_pct, null), 100) / 100
        as health,
    cell_of(
        placed_coordinate(position.frame, position.x, life.from_frame, life.created_x),
        placed_coordinate(position.frame, position.z, life.from_frame, life.created_z)
    ) as cell
from moments as moment
join knowledge_lives as life
    on life.team = moment.team and life.is_army
    and life.available_frame <= moment.frame and life.until_frame > moment.frame
asof left join positions as position
    on position.unit_id = life.unit_id and position.frame <= moment.frame
union all
select
    sighted.team,
    sighted.frame,
    'enemy',
    life.metal,
    life.tech,
    coalesce(sighted.health_pct, 100) / 100,
    sighted.cell
from enemy_placed as sighted
join shown_knowledge_lives as life
    on life.unit_id = sighted.unit_id and life.from_frame = sighted.from_frame
    and (life.is_army or life.is_scout)
where sighted.in_sight;

create or replace temp table health_cells as
select team, frame, cell.cx, cell.cz, side || '_army_damage' as name,
    1 - sum(metal * least(greatest(health, 0), 1)) / sum(metal) as value
from army_health
where metal > 0
group by all
union all
select team, frame, cell.cx, cell.cz, side || '_army_tech2', sum(metal)
from army_health
where tech >= 2
group by all;

-- The enemy towers and anti-air the team knows of (in sight or remembered), as the
-- metal of those whose weapons reach into a cell.
create or replace temp table reach_cells as
with grid as (
    select column_index as cx, row_index as cz
    from range(getvariable('columns')) as columns(column_index)
    cross join range(getvariable('rows')) as rows(row_index)
),
reaching as (
    select
        tower.team,
        tower.frame,
        grid.cx,
        grid.cz,
        unnest(case
            when tower.building = 'antiair' then ['enemy_antiair_reach']
            when tower.map_weapon then ['enemy_tower_reach', 'enemy_map_weapon_reach']
            else ['enemy_tower_reach', 'enemy_local_tower_reach']
        end) as name,
        tower.metal
    from enemy_buildings as tower
    join grid
        on (
            pow(greatest(grid.cx * getvariable('cell') - tower.x, 0, tower.x - (grid.cx + 1) * getvariable('cell')), 2)
            + pow(greatest(grid.cz * getvariable('cell') - tower.z, 0, tower.z - (grid.cz + 1) * getvariable('cell')), 2)
        ) <= pow(tower.range, 2)
    where tower.building in ('towers', 'antiair') and tower.range > 0
)

select team, frame, cx::integer as cx, cz::integer as cz, name, sum(metal) as value
from reaching
group by all;

-- Metal in wrecks and heaps (features made during the game) where they lie.
create or replace temp table wreck_cells as
select
    moment.team,
    moment.frame,
    cell_of(feature.x, feature.z).cx as cx,
    cell_of(feature.x, feature.z).cz as cz,
    'wreck_metal' as name,
    sum(feature.metal) as value
from moments as moment
join feature_states as feature
    on feature.from_frame <= moment.frame and feature.until_frame > moment.frame
join feature_lives as life
    on life.feature_order = feature.feature_order and life.created_frame > 0
where feature.metal > 0
group by all;

-- The enemy starts (`enemy_starts`: the map's start spots on the enemy's side) the team
-- has not yet seen cleared, judged at each coverage sample: a start is cleared, for good, once within
-- `clear_frames` the team saw `clear_coverage` of the ground within `commander_reach`
-- of it, had a ground unit within `clear_reach` of it and saw no enemy commander within
-- `commander_reach` of it.
create or replace temp table start_samples as
select
    sample.ally_team,
    start.spot as owner,
    sample.frame,
    avg((sample.frame - coalesce(sample.last_seen_frame, -getvariable('clear_frames') - 1)
        <= getvariable('clear_frames'))::integer) as coverage
from coverage_squares as sample
join enemy_starts as start
    on start.ally_team = sample.ally_team
    and pow(sample.x - start.x, 2) + pow(sample.z - start.z, 2)
        <= pow(getvariable('commander_reach'), 2)
group by all;

create or replace temp table start_visits as
with samples as (select distinct ally_team, frame from start_samples),
ground as (
    select samples.ally_team, samples.frame, life.unit_id, life.from_frame, life.created_x,
        life.created_z
    from samples
    join general_lives as life
        on life.ally_team = samples.ally_team
        and life.available_frame <= samples.frame and life.until_frame > samples.frame
    where (life.is_army or life.is_scout) and life.class not in ('air', 'fighter', 'naval')
),
ground_placed as (
    select
        ground.ally_team,
        ground.frame,
        placed_coordinate(position.frame, position.x, ground.from_frame, ground.created_x) as x,
        placed_coordinate(position.frame, position.z, ground.from_frame, ground.created_z) as z
    from ground
    asof left join positions as position
        on position.unit_id = ground.unit_id and position.frame <= ground.frame
),
commanders as (
    select distinct samples.ally_team, samples.frame, life.unit_id, life.from_frame,
        life.created_x, life.created_z
    from samples
    join enemy_sightings as sighting
        on sighting.viewer_ally_team = samples.ally_team and sighting.in_sight
        and sighting.seen_from <= samples.frame and sighting.seen_until > samples.frame
    join shown_lives as life
        on life.unit_id = sighting.unit_id and life.from_frame = sighting.from_frame
        and life.class = 'commander'
),
commanders_placed as (
    select
        commanders.ally_team,
        commanders.frame,
        placed_coordinate(position.frame, position.x, commanders.from_frame, commanders.created_x)
            as x,
        placed_coordinate(position.frame, position.z, commanders.from_frame, commanders.created_z)
            as z
    from commanders
    asof left join enemy_positions as position
        on position.unit_id = commanders.unit_id and position.from_frame = commanders.from_frame
        and position.ally_team = commanders.ally_team and position.in_sight
        and position.frame <= commanders.frame
)

select ally_team, owner, frame, bool_or(ground) as ground, bool_or(commander) as commander
from (
    select placed.ally_team, start.spot as owner, placed.frame, true as ground, false as commander
    from ground_placed as placed
    join enemy_starts as start
        on start.ally_team = placed.ally_team
        and pow(placed.x - start.x, 2) + pow(placed.z - start.z, 2)
            <= pow(getvariable('clear_reach'), 2)
    union all
    select placed.ally_team, start.spot, placed.frame, false, true
    from commanders_placed as placed
    join enemy_starts as start
        on start.ally_team = placed.ally_team
        and pow(placed.x - start.x, 2) + pow(placed.z - start.z, 2)
            <= pow(getvariable('commander_reach'), 2)
)
group by all;

create or replace temp table starts_cleared as
with checks as (
    select
        sample.ally_team,
        sample.owner,
        sample.frame,
        sample.coverage,
        max(if(visit.ground, sample.frame, null)) over recent as ground_frame,
        max(if(visit.commander, sample.frame, null)) over recent as commander_frame
    from start_samples as sample
    left join start_visits as visit using (ally_team, owner, frame)
    window recent as (
        partition by sample.ally_team, sample.owner order by sample.frame
        rows between unbounded preceding and current row
    )
)

select ally_team, owner, min(frame) as cleared_frame
from checks
where coverage >= getvariable('clear_coverage')
    and frame - ground_frame <= getvariable('clear_frames')
    and coalesce(frame - commander_frame > getvariable('clear_frames'), true)
group by all;

create or replace temp table start_cells as
select
    moment.team,
    moment.frame,
    cell_of(start.x, start.z).cx as cx,
    cell_of(start.x, start.z).cz as cz,
    'enemy_starts_uncleared' as name,
    count(*) as value
from moments as moment
join enemy_starts as start on start.ally_team = moment.ally_team
left join starts_cleared as cleared
    on cleared.ally_team = moment.ally_team and cleared.owner = start.spot
where coalesce(cleared.cleared_frame > moment.frame, true)
group by all;

create or replace temp table knowledge_cells as
select team, frame, cx, cz, name, value::float as value
from (
    select * from structure_cells
    union all select * from sight_cells
    union all select * from memory_cells
    union all select * from past_enemy_cells
    union all select * from commander_cells
    union all select * from heading_cells
    union all select * from health_cells
    union all select * from reach_cells
    union all select * from wreck_cells
    union all select * from start_cells
)
where value <> 0;

-- The moment's economy: the player's and its team's income (`resources`, the last
-- sample up to the moment), and the most enemy army metal the team had in sight at
-- once at any of the player's moments so far.
create or replace temp table knowledge_globals as
with income as (
    select moment.team, moment.frame, resource.team as earner, resource.metal_income,
        resource.energy_income
    from moments as moment
    join teams as earner on earner.ally_team = moment.ally_team
    asof join resources as resource
        on resource.team = earner.team and resource.frame <= moment.frame
),
seen_army as (
    select moment.team, moment.frame, coalesce(sum(life.metal), 0) as metal
    from moments as moment
    left join enemies_in_view as sighted
        on sighted.viewer_team = moment.team and sighted.frame = moment.frame and sighted.in_sight
    left join shown_lives as life
        on life.unit_id = sighted.unit_id and life.from_frame = sighted.from_frame
        and (life.is_army or life.is_scout)
    group by all
)

unpivot (
    select
        income.team,
        income.frame,
        sum(income.metal_income) filter (income.earner = income.team) as own_metal_income,
        sum(income.energy_income) filter (income.earner = income.team) as own_energy_income,
        sum(income.metal_income) as team_metal_income,
        sum(income.energy_income) as team_energy_income,
        any_value(largest.metal) as largest_enemy_army
    from income
    join (
        select team, frame, max(metal) over (
            partition by team order by frame rows between unbounded preceding and current row
        ) as metal
        from seen_army
    ) as largest using (team, frame)
    group by all
) on columns(* exclude (team, frame)) into name name value value;
