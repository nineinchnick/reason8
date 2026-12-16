-- Only sight conveys the enemy type. Long-range enemies can reach beyond
-- the exposure radius, but cannot by themselves create a pre-hit moment.
create or replace temp table threats as
with visible as (
    select mobile.game, mobile.frame, sight.ally_team, mobile.x, mobile.z,
        mobile.metal, mobile.range, true as army
    from track as mobile
    join seen as sight using (game, unit_id)
    where mobile.is_army and mobile.ally_team <> sight.ally_team
        and mobile.frame >= sight.from_frame and mobile.frame < sight.until_frame
    union all
    select building.game, tick.frame, sight.ally_team, building.x, building.z,
        building.metal, building.range, false as army
    from structures as building
    join seen as sight using (game, unit_id)
    join (select distinct game, frame from track) as tick using (game)
    where building.ally_team <> sight.ally_team
        and tick.frame >= greatest(building.from_frame, sight.from_frame)
        and tick.frame < least(building.until_frame, sight.until_frame)
),
pairs as (
    select unit.game, unit.frame, unit.unit_id, unit.range as own_range,
        enemy.army, enemy.metal, enemy.range,
        sqrt((unit.x::double - enemy.x)^2 + (unit.z::double - enemy.z)^2) as distance
    from track as unit
    join visible as enemy using (game, frame, ally_team)
    where unit.is_army and unit.class <> 'air'
)
select game, frame, unit_id,
    sum(metal) filter (army and distance <= getvariable('radius')) as seen_enemy_army_metal,
    count(*) filter (army and distance <= getvariable('radius')) as seen_enemy_army_units,
    sum(metal) filter (not army and distance <= getvariable('radius')) as enemy_defence_metal,
    sum(metal) filter (range > 0 and distance <= range) as enemy_in_range_metal,
    sum(metal) filter (range > 0 and distance <= range + 120) as enemy_near_range_metal,
    sum(metal) filter (distance <= getvariable('radius') and range > own_range) as outranged_enemy_metal,
    min(distance - range) filter (range > 0 and distance <= 720) as nearest_enemy_clearance
from pairs
where distance <= greatest(720, range + 120)
group by all;

-- Human games have no controller flag. Use the latest order in this life
-- and require actual progress home over the preceding second.
create or replace temp table withdrawing as
with moving as (
    select unit.game, unit.team, unit.unit_id, unit.frame, unit.from_frame,
        home.x, home.z, sqrt((unit.x - home.x)^2 + (unit.z - home.z)^2) as distance
    from track as unit
    join starts as home using (game, team)
    where unit.is_army
),
progress as (
    select *, lag(distance) over (
        partition by game, unit_id, from_frame order by frame
    ) as previous_distance
    from moving
)
select unit.game, unit.frame, unit.unit_id
from (select * from progress where distance < previous_distance) as unit
asof join new_orders as recent
    on unit.game = recent.game and unit.team = recent.team and unit.unit_id = recent.unit_id
    and unit.frame >= recent.frame
where recent.frame >= greatest(unit.from_frame, unit.frame - 300)
    and recent.command in (10, 15, 16)
    and sqrt((recent.x - unit.x)^2 + (recent.z - unit.z)^2)
        <= unit.previous_distance - getvariable('order_home');
