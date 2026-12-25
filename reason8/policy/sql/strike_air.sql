-- How near enemy bombers and gunships in sight are to each sample's builder. A builder whose
-- place is not known stands at the middle of its team's units, as in the sample's entities.
create or replace temp table strike_air as
with strikers as (
    select unit.team, unit.frame, unit.x::double as x, unit.z::double as z
    from view_units as unit
    join unit_traits as traits on traits.enemy and traits.type = unit.type
    where unit.match_id = $match_id
        and unit.side = getvariable('enemy')
        and unit.in_sight
        and traits.strike_air
),

middles as (
    select team, frame, avg(x) as x, avg(z) as z
    from view_units
    where match_id = $match_id and side = getvariable('own')
    group by all
),

distances as (
    select
        sample.sample_index,
        sqrt(
            (striker.x - coalesce(sample.builder_x, middle.x, 0)) ** 2
            + (striker.z - coalesce(sample.builder_z, middle.z, 0)) ** 2
        ) as distance
    from sample_rows as sample
    join strikers as striker
        on striker.team = sample.team and striker.frame = sample.state_frame
    left join middles as middle
        on middle.team = sample.team and middle.frame = sample.state_frame
)

select
    sample_index,
    least(min(distance), getvariable('no_strike_air')) as enemy_strike_air_distance,
    count(*) filter (distance < getvariable('strike_air_near')) as enemy_strike_air_within_2000,
    count(*) filter (distance < getvariable('strike_air_far')) as enemy_strike_air_within_4000
from distances
group by sample_index;
