-- Each player's view has its own row, even when teammates move on the same frame.
with views as (
    select *, row_number() over (order by team, frame) - 1 as moment
    from moments
), visible as (
    select
        views.moment, views.frame, if(life.team = views.team, 0, 2) as side,
        life.unit_id, life.moves, life.created_x, life.created_z, life.from_frame as known_from
    from views
    join lives as life on life.ally_team = views.ally_team
        and life.from_frame <= views.frame and views.frame < life.until_frame

    union all

    select
        views.moment, views.frame, 4 as side,
        life.unit_id, life.moves, life.created_x, life.created_z, sighting.seen_from as known_from
    from views
    join enemy_sightings as sighting on sighting.viewer_ally_team = views.ally_team
        and sighting.in_sight
        and sighting.seen_from <= views.frame and views.frame < sighting.seen_until
    join lives as life on life.unit_id = sighting.unit_id and life.from_frame = sighting.from_frame
), located as (
    -- Static sites are known immediately. Only friendly mobiles can fall
    -- back to their creation point before the first sample in this life.
    select moment, side + 1 as channel, created_x as x, created_z as z
    from visible where not moves

    union all

    select
        visible.moment, visible.side as channel,
        if(point.frame >= known_from, point.x, created_x) as x,
        if(point.frame >= known_from, point.z, created_z) as z
    from (select * from visible where moves) as visible
    asof left join positions as point
        on point.unit_id = visible.unit_id and point.frame <= visible.frame
    where side <> 4 or point.frame >= known_from
)
select
    moment, channel,
    least($size - 1, greatest(0, floor($size * x / $width)))::integer as x,
    least($size - 1, greatest(0, floor($size * z / $depth)))::integer as z,
    least(255, count(*))::utinyint as units
from located
group by all;
