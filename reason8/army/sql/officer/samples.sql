with states as (
    select a.*,q.frame as queue_frame,q.sent_x,q.sent_z,h.seen,h.radar
    from army a asof left join queue_ends q on a.unit_id=q.unit_id and a.frame>=q.frame
    asof left join history h on a.ally_team=h.ally_team and a.tile=h.tile and a.frame>=h.frame
)
select d.task,d.frame,d.issued,d.gesture,d.action_frame,d.unit_id,d.born,a.team,
    a.x,a.z,a.dx,a.dz,a.health_pct,a.loss,a.speed,a.range,
    if(queue_frame>=a.born,sent_x,null) as order_x,
    if(queue_frame>=a.born,sent_z,null) as order_z,
    if(queue_frame>=a.born,a.frame-queue_frame,null) as queue_age,
    round(fx)::int fx,round(fz)::int fz,friendly,hostile,reach,
    a.frame-seen as sight_age,a.frame-radar as radar_age,
    crew.rx as rx,crew.rz as rz,crew.power as power,
    commander,factory,extractor_damage,
    d.gx,d.gz,d.command,d.shift,d.selected,d.tx,d.tz,
    coalesce(a.died and a.until_frame<=a.frame+30,false) as death,
    a.next_hp,a.nx,a.nz
from states a join decisions d using(unit_id,born,frame)
left join friends using(ally_team,frame,tile)
left join repairs using(ally_team,frame,tile)
left join threats using(ally_team,frame,tile)
left join damage using(team,frame)
order by d.frame,d.task,d.gesture,d.unit_id
