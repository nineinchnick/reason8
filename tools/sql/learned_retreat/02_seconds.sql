-- Every exposed second or second in which an army unit took enemy damage, a moment a retreat could be
-- decided ("a hit second"), with what its team could know then and what happened
-- after. Follow-up columns read the full state and are
-- for analysis and labels only, never inputs.
--
-- A fight of a unit ("an episode") starts at a hit second with no enemy damage to the
-- unit in the 20 s before; it is the same fight while the gaps stay shorter.
-- Variables: `radius` (elmos around the unit for the local balance), `episode_gap`,
-- `order_away`, `order_home` (elmos, see below).

create or replace temp table hit_history as
with army_hits as (
    select hurt.game, hurt.frame, hurt.unit_id, hurt.damage, hurt.attacker, hurt.from_frame, unit.until_frame, unit.died,
        unit.team, unit.ally_team, unit.unit_def, unit.class, unit.metal,
        unit.max_health, unit.speed, unit.range, unit.x::double as x,
        unit.z::double as z, unit.health_pct
    from enemy_damage as hurt
    join track as unit using (game, frame, unit_id, from_frame)
    where unit.is_army and unit.class <> 'air'
),

gaps as (
    select *,
        frame - lag(frame) over (partition by game, unit_id, from_frame order by frame) as gap
    from army_hits
),

episodes as (
    select *,
        sum(coalesce(gap > getvariable('episode_gap'), true)::integer) over (
            partition by game, unit_id, from_frame order by frame rows unbounded preceding
        ) as episode
    from gaps
)

select *,
    frame - first_value(frame) over (partition by game, unit_id, from_frame, episode order by frame)
        as frames_into_episode
from episodes;

create or replace temp table hits as
select * from hit_history
union all
select unit.game, unit.frame, unit.unit_id, 0, null, unit.from_frame, unit.until_frame,
    unit.died, unit.team, unit.ally_team, unit.unit_def, unit.class, unit.metal,
    unit.max_health, unit.speed, unit.range, unit.x::double, unit.z::double, unit.health_pct,
    null, history.episode,
    if(unit.frame - history.frame <= getvariable('episode_gap'),
        history.frames_into_episode + unit.frame - history.frame, 0)
from track as unit
join threats using (game, frame, unit_id)
asof left join hit_history as history
    on unit.game = history.game and unit.unit_id = history.unit_id
    and unit.from_frame = history.from_frame and unit.frame >= history.frame
where threats.exposed and unit.frame is distinct from history.frame;

-- Where the main attacker stood: a mobile unit's place that second, else a structure's.
create or replace temp table attacker_places as
select hit.game, hit.frame, hit.unit_id,
    coalesce(mobile.x::double, standing.x) as attacker_x,
    coalesce(mobile.z::double, standing.z) as attacker_z
from hits as hit
left join track as mobile
    on mobile.game = hit.game and mobile.frame = hit.frame and mobile.unit_id = hit.attacker
left join structures as standing
    on standing.game = hit.game and standing.unit_id = hit.attacker
    and hit.frame >= standing.from_frame and hit.frame < standing.until_frame;

-- Army near each hit unit that second, own side and enemy, and of the enemy what the
-- unit's ally team had in sight.
create or replace temp table neighbours as
with pairs as (
    select hit.game, hit.frame, hit.unit_id, hit.team as own_team, other.unit_id as other_id,
        other.team, other.metal, other.is_army, other.class,
        sqrt((other.x - hit.x)^2 + (other.z - hit.z)^2) as distance
    from hits as hit
    join track as other using (game, frame, ally_team)
    where other.is_army or other.class = 'commander'
)
select game, frame, unit_id,
    sum(metal) filter (is_army and other_id <> unit_id
        and distance <= getvariable('radius')) as side_army_metal,
    sum(metal) filter (is_army and other_id <> unit_id
        and distance <= getvariable('radius') and team = own_team) as own_army_metal,
    count(*) filter (is_army and other_id <> unit_id
        and distance <= getvariable('radius')) as side_army_units,
    min(distance) filter (class = 'commander' and team = own_team)
        as own_commander_distance
from pairs
group by all;

-- Enemy defences near each hit unit in the unit's ally team's sight that second.
-- These are included in threats alongside the visible mobile units.

-- The enemy's starts, averaged: where the front points to.
create or replace temp table enemy_starts as
select own.game, own.team, avg(enemy.x) as x, avg(enemy.z) as z
from batch_teams as own
join batch_teams as other_team
    on other_team.game = own.game and other_team.ally_team <> own.ally_team
join starts as enemy on enemy.game = other_team.game and enemy.team = other_team.team
group by own.game, own.team;

create or replace temp table seconds as
with recent as (
    select hit.game, hit.frame, hit.unit_id,
        (
            select coalesce(sum(before.damage), 0) from enemy_damage as before
            where before.game = hit.game and before.unit_id = hit.unit_id
                and before.from_frame = hit.from_frame
                and before.frame > hit.frame - 150 and before.frame <= hit.frame
        ) as damage_5s,
        if(hit.died, hit.until_frame, null) as death_frame
    from hits as hit
),

later_places as (
    select hit.game, hit.frame, hit.unit_id, later.x as x_10s, later.z as z_10s,
        earlier.health_pct as health_pct_5s_before
    from hits as hit
    left join track as later
        on later.game = hit.game and later.unit_id = hit.unit_id
        and later.from_frame = hit.from_frame and later.frame = hit.frame + 300
    left join track as earlier
        on earlier.game = hit.game and earlier.unit_id = hit.unit_id
        and earlier.from_frame = hit.from_frame and earlier.frame = hit.frame - 150
),

orders as (
    select hit.game, hit.frame, hit.unit_id,
        min(new.frame) filter (
            where new.command in (10, 15, 16) and new.x is not null
                and sqrt((new.x - own_start.x) ^ 2 + (new.z - own_start.z) ^ 2)
                    <= sqrt((hit.x - own_start.x) ^ 2 + (hit.z - own_start.z) ^ 2)
                        - getvariable('order_home')
                and sqrt(
                    (new.x - coalesce(place.attacker_x, hit.x)) ^ 2
                    + (new.z - coalesce(place.attacker_z, hit.z)) ^ 2
                ) >= sqrt(
                    (hit.x - coalesce(place.attacker_x, hit.x)) ^ 2
                    + (hit.z - coalesce(place.attacker_z, hit.z)) ^ 2
                ) + getvariable('order_away')
        ) - hit.frame as away_order_after
    from hits as hit
    join attacker_places as place
        on place.game = hit.game and place.frame = hit.frame and place.unit_id = hit.unit_id
    join starts as own_start on own_start.game = hit.game and own_start.team = hit.team
    join new_orders as new
        on new.game = hit.game and new.unit_id = hit.unit_id
        and new.team = hit.team and new.frame >= hit.from_frame and new.frame < hit.until_frame
        and new.frame > hit.frame - 15 and new.frame <= hit.frame + 300
    group by hit.game, hit.frame, hit.unit_id
)

select
    hit.game, hit.frame, hit.unit_id, hit.team, hit.ally_team, hit.unit_def, hit.class,
    hit.metal, hit.max_health, hit.speed, hit.range,
    hit.health_pct, hit.x, hit.z,
    hit.frames_into_episode,
    hit.damage / nullif(hit.max_health, 0) as damage_1s_share,
    recent.damage_5s / nullif(hit.max_health, 0) as damage_5s_share,
    later.health_pct_5s_before,
    coalesce(near.side_army_metal, 0) as side_army_metal,
    coalesce(near.own_army_metal, 0) as own_army_metal,
    coalesce(near.side_army_units, 0) as side_army_units,
    coalesce(threat.seen_enemy_army_metal, 0) as seen_enemy_army_metal,
    coalesce(threat.seen_enemy_army_units, 0) as seen_enemy_army_units,
    coalesce(threat.enemy_defence_metal, 0) as enemy_defence_metal,
    sqrt((hit.x - own_start.x) ^ 2 + (hit.z - own_start.z) ^ 2) as home_distance,
    sqrt((hit.x - enemy_start.x) ^ 2 + (hit.z - enemy_start.z) ^ 2) as enemy_home_distance,
    coalesce(threat.enemy_in_range_metal, 0) as enemy_in_range_metal,
    coalesce(threat.enemy_near_range_metal, 0) as enemy_near_range_metal,
    coalesce(threat.outranged_enemy_metal, 0) as outranged_enemy_metal,
    -- Recoil's AI reads midPos but Spring.GetUnitPosition exports the base.
    -- Use the same distance bands as RetreatInputs.h to limit that offset.
    coalesce(120 * floor(threat.nearest_enemy_clearance / 120), getvariable('radius'))
        as nearest_enemy_clearance,
    coalesce(350 * floor(near.own_commander_distance / 350), 9999) as own_commander_distance,
    coalesce(near.own_commander_distance <= 350, false) as commander_screen,
    recent.death_frame,
    -- How far the unit got from where its attacker stood, and toward its own start.
    sqrt(
        (later.x_10s - coalesce(attacker.attacker_x, hit.x)) ^ 2
        + (later.z_10s - coalesce(attacker.attacker_z, hit.z)) ^ 2
    ) - sqrt(
        (hit.x - coalesce(attacker.attacker_x, hit.x)) ^ 2
        + (hit.z - coalesce(attacker.attacker_z, hit.z)) ^ 2
    ) as away_10s,
    sqrt((hit.x - own_start.x) ^ 2 + (hit.z - own_start.z) ^ 2)
        - sqrt((later.x_10s - own_start.x) ^ 2 + (later.z_10s - own_start.z) ^ 2)
        as home_10s,
    orders.away_order_after
from hits as hit
join recent using (game, frame, unit_id)
join attacker_places as attacker using (game, frame, unit_id)
left join later_places as later using (game, frame, unit_id)
left join neighbours as near using (game, frame, unit_id)
left join threats as threat using (game, frame, unit_id)
left join orders using (game, frame, unit_id)
left join starts as own_start on own_start.game = hit.game and own_start.team = hit.team
left join enemy_starts as enemy_start
    on enemy_start.game = hit.game and enemy_start.team = hit.team;
