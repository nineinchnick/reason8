-- Count each full view once, before the nearest units are packed into a sample.
-- Only own units use a clipped type for construction. Unknown enemy types still
-- count as radar contacts, but cannot contribute traits to the visible army.
create or replace temp table view_totals as
with units as (
    select
        unit.team,
        unit.frame,
        unit.side = getvariable('enemy') and unit.in_sight as seen,
        unit.side = getvariable('enemy') and not unit.in_sight as radar,
        unit.side = getvariable('ally') as ally,
        unit.side = getvariable('own') and not traits.moves as building,
        -- Match the loader's snapshot rounding before doing cost arithmetic in double.
        case when building then
            round_even(least(1, greatest(0, unit.build)) * 100, 0)::double
        end as build_pct,
        traits.moves and not traits.can_fly as ground,
        traits.moves,
        traits.can_fly,
        traits.armed,
        traits.metal_cost,
        greatest(0, traits.metal_cost) as cost
    from view_units as unit
    left join unit_traits as traits
        on traits.enemy = (unit.side = getvariable('enemy'))
        and traits.type = case when unit.side = getvariable('own')
            then greatest(0, least(unit.type, (select max(type) from unit_traits)))
            else unit.type end
    where unit.match_id = ?
        and (unit.side <> getvariable('own') or not unit.finished)
),

classified as (
    select
        *,
        building and build_pct < 100 as unfinished,
        ground and cost < getvariable('heavy_mobile') as light,
        ground and cost >= getvariable('heavy_mobile') and cost < getvariable('t3_mobile') as heavy,
        ground and cost >= getvariable('t3_mobile') as t3
    from units
)

select
    team,
    frame,
    sum(metal_cost * (1 - build_pct / 100)) filter (unfinished) as unfinished_metal_remaining,
    count(*) filter (unfinished and metal_cost >= getvariable('heavy_structure'))
        as unfinished_heavy_count,
    count(*) filter (seen and light) as enemy_seen_mobile_light,
    count(*) filter (seen and heavy) as enemy_seen_mobile_heavy,
    count(*) filter (seen and t3) as enemy_seen_mobile_t3,
    count(*) filter (seen and can_fly) as enemy_seen_air,
    count(*) filter (seen and not moves and armed) as enemy_seen_defense,
    sum(cost) filter (seen) as enemy_seen_metal,
    count(*) filter (radar) as enemy_radar_count,
    count(*) filter (ally and light) as ally_mobile_light,
    count(*) filter (ally and heavy) as ally_mobile_heavy,
    count(*) filter (ally and t3) as ally_mobile_t3,
    count(*) filter (ally and can_fly) as ally_air,
    sum(cost) filter (ally and (moves or armed)) as ally_combat_metal
from classified
group by team, frame;
