-- What the player's team knew at each moment, per cell: run after `lives.sql` and
-- `enemy_sightings.sql` of `reason8/context/sql/shared` have seen the final moments.
-- One row per moment, cell and quantity (`name`), only where it is not zero.
create or replace temp table friendly_placed as
select
    moment.team as viewer,
    moment.frame,
    life.team = moment.team as own,
    life.class,
    life.metal,
    life.extractor,
    life.is_army,
    life.is_scout,
    cell_of(
        placed_coordinate(position.frame, position.x, life.from_frame, life.created_x),
        placed_coordinate(position.frame, position.z, life.from_frame, life.created_z)
    ) as cell
from moments as moment
join general_lives as life
    on life.ally_team = moment.ally_team
    and life.available_frame <= moment.frame and life.until_frame > moment.frame
asof left join positions as position
    on position.unit_id = life.unit_id and position.frame <= moment.frame;

create or replace temp table friendly_cells as
unpivot (
    select
        viewer as team, frame, cell.cx, cell.cz,
        sum(metal) filter (own and is_army) as own_army,
        sum(metal) filter (own and is_scout) as own_scouts,
        sum(metal) filter (not own and (is_army or is_scout)) as ally_army,
        count(*) filter (own and extractor) as own_extractors,
        count(*) filter (not own and extractor) as ally_extractors,
        count(*) filter (own and class = 'builder') as own_builders,
        count(*) filter (own and class = 'commander') as own_commander,
        sum(metal) filter (own and class in ('factory', 'structure', 'defence') and not extractor)
            as own_structures,
        sum(metal) filter (not own and class in ('factory', 'structure', 'defence') and not extractor)
            as ally_structures
    from friendly_placed
    group by all
) on columns(* exclude (team, frame, cx, cz)) into name name value value;

-- The enemy in the team's sight or on its radar, as the engine shows it (`shown_lives`).
-- On radar only a blip is known, at its place off by radar's error (`radar_error.sql`).
create or replace temp table enemy_placed as
select
    enemy.viewer_team as team,
    enemy.unit_id,
    enemy.from_frame,
    position.health_pct,
    enemy.frame,
    enemy.in_sight,
    life.team as owner,
    life.class,
    life.metal,
    life.is_army,
    life.is_army or life.is_scout as mobile_army,
    life.moves,
    cell_of(
        placed_coordinate(position.frame, position.x, life.from_frame, life.created_x)
            + if(enemy.in_sight, 0, radar_error(enemy.unit_id, enemy.frame).x),
        placed_coordinate(position.frame, position.z, life.from_frame, life.created_z)
            + if(enemy.in_sight, 0, radar_error(enemy.unit_id, enemy.frame).z)
    ) as cell
from enemies_in_view as enemy
join teams as viewer on viewer.team = enemy.viewer_team
join shown_lives as life
    on life.unit_id = enemy.unit_id and life.from_frame = enemy.from_frame
asof left join enemy_positions as position
    on position.unit_id = enemy.unit_id and position.from_frame = enemy.from_frame
    and position.ally_team = viewer.ally_team
    and position.in_sight = enemy.in_sight and position.frame <= enemy.frame;

create or replace temp table enemy_cells as
unpivot (
    select
        team, frame, cell.cx, cell.cz,
        sum(metal) filter (in_sight and mobile_army) as enemy_army,
        sum(metal) filter (in_sight and not moves) as enemy_structures,
        count(*) filter (not in_sight) as enemy_radar,
        count(distinct owner) filter (in_sight and mobile_army) as enemy_players
    from enemy_placed
    group by all
) on columns(* exclude (team, frame, cx, cz)) into name name value value;

-- The army of the player, of its allies and of the enemy in sight, per class (`own_`,
-- `ally_` and `enemy_` and the class; scouts are kept apart).
create or replace temp table class_cells as
select viewer as team, frame, cell.cx, cell.cz, if(own, 'own_', 'ally_') || class as name,
    sum(metal) as value
from friendly_placed
where is_army
group by all
union all
select team, frame, cell.cx, cell.cz, 'enemy_' || class, sum(metal)
from enemy_placed
where in_sight and is_army
group by all;

-- The team's units hurt and lost recently.
create or replace temp table hurt_cells as
with placed as (
    select moment.team, moment.frame, hurt.how, hurt.metal, moment.frame - hurt.frame as age,
        cell_of(hurt.x, hurt.z) as cell
    from moments as moment
    join teams as hurt_team on hurt_team.ally_team = moment.ally_team
    join hurt
        on hurt.team = hurt_team.team
        and hurt.frame <= moment.frame
        and hurt.frame > moment.frame - getvariable('loss_frames')
)

unpivot (
    select
        team, frame, cell.cx, cell.cz,
        count(*) filter (how <> 'lost' and age < getvariable('damage_frames')) as damaged,
        sum(metal) filter (how = 'lost') as lost_metal
    from placed
    group by all
) on columns(* exclude (team, frame, cx, cz)) into name name value value;

-- Events of `04_events.sql` before the moment, each weighed by how recent it is: 1 now,
-- half after `event_half_life_frames`, none after `event_frames`.
create or replace temp table event_cells as
select
    moment.team,
    moment.frame,
    cell_of(event.x, event.z).cx as cx,
    cell_of(event.x, event.z).cz as cz,
    'event_' || event.kind as name,
    sum(pow(0.5, (moment.frame - event.frame) / getvariable('event_half_life_frames'))) as value
from moments as moment
join events as event
    on event.team = moment.team
    and event.frame <= moment.frame
    and event.frame > moment.frame - getvariable('event_frames')
group by all;

create or replace temp table moment_cells as
select team, frame, cx, cz, name, value::float as value from friendly_cells where value <> 0
union all
select team, frame, cx, cz, name, value::float from enemy_cells where value <> 0
union all
select team, frame, cx, cz, name, value::float from hurt_cells where value <> 0
union all
select team, frame, cx, cz, name, value::float from event_cells
union all
select team, frame, cx, cz, name, value::float from class_cells where value <> 0;
