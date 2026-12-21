-- Project onto the line from allied starts to map centre. Zero is midfield,
-- one is the mirror of the allied start line. No enemy spawns are needed.
create or replace temp macro progress(direction,px,pz) as
    (((px)-direction.cx)*direction.dx + ((pz)-direction.cz)*direction.dz)
        / nullif(direction.dx**2+direction.dz**2,0);

create or replace temp table raid_ground as
select p.key,p.unit_id,p.unit_def,p.from_frame,p.finished_frame,p.until_frame,
       p.class='scout' and t.range>0 as scout,
       exists (select 1 from events e where e.kind='destroyed' and e.unit_id=p.unit_id
          and e.team=player() and e.frame=p.until_frame and in_window(e.frame)) as lost
from present p join types t using(unit_def)
where side='own' and p.moves and p.class in
    ('scout','raider','assault','artillery','support','antiair');

create or replace temp table raid_direction as
with starts as (
    select team,x,z from units
    where match_id=getvariable('clip_match') and from_frame=0 and moves
        and team in (select team from sides where ally_team=(
            select ally_team from sides where team=player()))
)
select map_x/2 as cx,map_z/2 as cz,cx-avg(x) as dx,cz-avg(z) as dz,
       avg(x) filter(team=player()) as home_x,avg(z) filter(team=player()) as home_z
from starts cross join game group by map_x,map_z;

create or replace temp table raid_orders as
with direction as (from raid_direction), points as (
    select record.key as key,pt[1] as tick,pt[2] as x,pt[3] as z
    from tracks,unnest(record.path) as u(pt)
), motion as (
    select key,tick,progress(direction,x,z) as position,
           tick-lag(tick) over by_unit=30 and position>lag(position) over by_unit as outward
    from points semi join raid_ground using(key) cross join direction
    window by_unit as (partition by key order by tick)
), travel as (
    select *,max(tick) filter(outward is not true) over (
        partition by key order by tick rows unbounded preceding
    ) as since
    from motion
), recipients as (
    select gesture_seq,frame,command,shift,unnest(unit_ids) as unit_id,
        case when command in ('MOVE','FIGHT') and (len(params)=3
             or (len(params)=6 and via='COMMAND' and selection_size=1))
             then progress(direction,params[1],params[3]) end as goal,
        case when command in ('ATTACK','UNIT_SET_TARGET','UNIT_SET_TARGET_NO_GROUND')
             and len(params)=1 then params[1] end as target
    from packets cross join direction
    where player_slot=player() and in_window(frame) and not inserted
        and command in ('MOVE','FIGHT','ATTACK','UNIT_SET_TARGET','UNIT_SET_TARGET_NO_GROUND',
                        'STOP','GUARD','PATROL','WAIT')
), orders as (
    select r.*,g.key,coalesce(g.finished_frame<frame,false) as ready,
           p.tick,p.since,p.position,progress(direction,home_x,home_z) as home
    from recipients r join raid_ground g using(unit_id)
    asof left join travel p on p.key=g.key and p.tick<r.frame
    cross join direction
    where r.frame>g.from_frame and r.frame<=coalesce(g.until_frame,last_tick())
), sightings as (
    select p.unit_id,v.record.fromTick as seen,v.record.toTick as gone,t.extractor,
           p.key,pt.tick,progress(direction,pt.x,pt.z)<0 as threat
    from vision v join present p on p.key=v.record.key
    join types t on t.unit_def=p.unit_def
    left join points pt on pt.key=p.key and pt.tick>=v.record.fromTick
        and pt.tick<v.record.toTick
    cross join direction
    where v.record.sense='los' and (t.extractor or p.class='scout')
      and v.record.fromTick>=p.from_frame
      and (pt.tick is not null or t.extractor)
    -- A scout can cross midfield within one sight interval. Only a change
    -- of side or a new sighting gives fresh evidence of an arrival.
    qualify threat is distinct from lag(threat) over (
        partition by p.key,v.record.fromTick,v.record.toTick order by pt.tick
    ) or t.extractor
), gestures as (
    select gesture_seq,frame,command,shift,
           list(distinct key order by key) filter(ready) as members,
           list({key:key,since:since,tick:tick} order by key)
               filter(ready and since<tick and frame-tick<=30) as travel,
           bool_and(goal is not null and position is not null) filter(ready)
               and avg(goal) filter(ready)>avg(position) filter(ready) as advancing,
           avg(goal) filter(ready)>0 as across,
           -- A deep destination is closer to the mirrored start line than midfield.
           avg(goal) filter(ready)>0.5 as deep,
           avg(goal) filter(ready)<avg(position) filter(ready)
               and avg(goal) filter(ready)<0 as inward,
           avg(goal) filter(ready)<=min(home) as at_home,
           bool_or(exists (select 1 from sightings s where s.unit_id=target and s.extractor
              and s.seen<frame and s.gone>=frame)) filter(ready) as targeted
    from orders group by gesture_seq,frame,command,shift
)
select g.* exclude(travel),coalesce(travel,[]) as travel,
       (select max(seen) from sightings where extractor and seen<g.frame) as last_extractor,
       -- The second most recent distinct scout distinguishes an incoming group
       -- from repeated sight of a single scout.
       (select max(tick,2)[2] from (
           select max(s.tick) as tick from sightings s
           where s.tick<g.frame group by s.key
           having arg_max(s.threat,s.tick)
       )) as incoming
from gestures g where members is not null order by frame,gesture_seq;
