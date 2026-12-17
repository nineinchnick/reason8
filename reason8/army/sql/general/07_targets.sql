-- Where the player's army of each moment stood then and `horizons` later: each unit of
-- the moment's army at its last position up to then, so a unit that died on the way
-- counts where it died, by unit class (scouts are kept apart from the army).
create or replace temp table moment_targets as
with horizons as (
    select unnest(getvariable('horizons'))::integer as horizon
),
placed as (
    select
        moment.team,
        moment.frame,
        horizon.horizon,
        life.is_scout,
        life.class,
        life.metal,
        cell_of(
            placed_coordinate(position.frame, position.x, life.from_frame, life.created_x),
            placed_coordinate(position.frame, position.z, life.from_frame, life.created_z)
        ) as cell,
        life.unit_id
    from moments as moment
    cross join horizons as horizon
    join general_lives as life
        on life.team = moment.team and (life.is_army or life.is_scout)
        and life.available_frame <= moment.frame and life.until_frame > moment.frame
    asof left join positions as position
        on position.unit_id = life.unit_id
        and position.frame <= least(moment.frame + horizon.horizon, life.until_frame - 1)
)

select team, frame, horizon, is_scout, class, cell.cx, cell.cz, sum(metal)::float as metal
from placed
group by all;
