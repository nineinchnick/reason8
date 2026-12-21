create or replace temp table candidates as
select moment.team, moment.frame,
    concat(life.unit_id, '@', life.from_frame) as key,
    life.class, life.metal,
    placed_coordinate(p.frame, p.x, life.from_frame, life.created_x) as x,
    placed_coordinate(p.frame, p.z, life.from_frame, life.created_z) as z,
    if(p.frame >= life.from_frame, coalesce(p.health_pct, 100), 100) as health,
    if(a.frame >= life.from_frame, a.command, null) as command,
    if(a.frame >= life.from_frame, a.depth, null) as depth,
    if(q.frame >= life.from_frame, q.end_x, null) as end_x,
    if(q.frame >= life.from_frame, q.end_z, null) as end_z
from moments moment
join general_lives life on life.team = moment.team
    and life.available_frame <= moment.frame and moment.frame < life.until_frame
    and (life.is_army or life.is_scout) and life.moves
asof left join positions p on p.unit_id = life.unit_id and p.frame <= moment.frame
asof left join active_orders a
    on a.team = life.team and a.unit_id = life.unit_id and a.frame <= moment.frame
asof left join queue_ends q on q.unit_id = life.unit_id and q.frame <= moment.frame;

create or replace temp table decision_inputs as
select d.*, coalesce(sum(c.metal), 0) as metal, count(c.key) as units,
    getvariable('game')::bigint as match_id, getvariable('map_name') as map,
    getvariable('columns') as columns, getvariable('rows') as rows
from decisions d
left join candidates c on c.team = d.team and c.frame = d.frame and c.class <> 'scout'
group by all;

-- The running peak depends on which frames the reviewer picked. The current
-- and remembered enemy armies are still available on the map.
delete from knowledge_globals where name = 'largest_enemy_army';
