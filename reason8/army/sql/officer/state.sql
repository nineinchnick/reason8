create or replace temp table teams as
select t.team,t.ally_team,t.ai from (select unnest(teams) t from header) where not t.gaia;

create or replace temp table lives as
with changes as (
    select *, last_value(if(kind='given',null,kind) ignore nulls) over history as state,
        lead(frame,1,2147483647) over history as until_frame,
        lead(kind) over history as ending
    from events where kind in ('created','finished','destroyed','given')
    window history as (partition by unit_id order by frame,file_row_number)
), repair as (
    select u.name unit_def,u.build_power from (select unnest(unit_defs) u from header)
    where u.can_repair and u.build_power>0
)
select unit_id,team,ally_team,frame as born,until_frame,ending='destroyed' as died,
    x,z,class,metal,speed,k.range,extractor,moves,build_power,
    class in ('raider','assault','artillery','antiair','support') as fighter,ai
from changes join teams using(team) join kinds k using(unit_def) left join repair using(unit_def)
where state='finished' and frame<until_frame;

create or replace temp macro cell(x,z) as (floor(x/1024)::int+64*floor(z/1024)::int);
create or replace temp table track as
with samples as (
    select unit_id,frame,x,z,health_pct from positions
    union all
    select unit_id,frame,x,z,health_pct from units where build_pct>=100
)
select s.*,l.* exclude(unit_id,x,z),cell(s.x,s.z) as tile
from samples s join lives l using(unit_id)
where s.frame>=born and s.frame<until_frame and s.frame<getvariable('horizon')
    and (moves or build_power>0);

create or replace temp table army as
select *, x-lag(x) over history as dx,z-lag(z) over history as dz,
    lag(health_pct) over history-health_pct as loss,
    lead(health_pct) over history as next_hp,lead(x) over history as nx,lead(z) over history as nz
from track where fighter and not ai
window history as (partition by unit_id,born order by frame);

create or replace temp table damage as
select team,frame,
    sum(damage) filter(class='commander') as commander,
    sum(damage) filter(class='factory') as factory,
    sum(damage) filter(extractor) as extractor_damage
from unit_damage join kinds using(unit_def) group by all;

create or replace temp table friends as
select ally_team,frame,tile,avg(x) as fx,avg(z) as fz,sum(metal) as friendly
from track where fighter group by all;

create or replace temp table repairs as
with crews as (
    select ally_team,frame,x,z,build_power,unit_id from track where moves and build_power>0
    union all
    select ally_team,t.frame,x,z,build_power,unit_id from lives,
        lateral range(((born+29)//30)*30,least(until_frame,getvariable('horizon')),30) t(frame)
    where not moves and build_power>0
), places as (
    select distinct frame,ally_team,tile from army
)
select frame,ally_team,tile,
    arg_min(struct_pack(rx:=x,rz:=z,power:=build_power),
        (x-(tile%64*1024+512))^2+(z-(tile//64*1024+512))^2 order by unit_id) as crew
from places join crews using(frame,ally_team) group by all;

create or replace temp table contacts as
with spans as (
    select unit_id,ally_team,sense,entered,x,z,frame as first_seen,
        lead(frame,1,2147483647) over (
            partition by unit_id,ally_team,sense order by frame,file_row_number
        ) as ending
    from visibility
)
select s.*,l.range,l.metal,l.moves,l.born,l.until_frame
from spans s join lives l using(unit_id)
where entered and s.ally_team<>l.ally_team and first_seen>=born and first_seen<until_frame;

create or replace temp table threats as
with observed as (
    select c.ally_team,t.frame,t.tile,c.unit_id,c.range,c.metal
    from contacts c join track t using(unit_id,born)
    where sense='los' and c.moves and t.frame>=first_seen and t.frame<ending
    union all
    select ally_team,t.frame,cell(x,z),unit_id,c.range,metal from contacts c,
        lateral range(((first_seen+29)//30)*30,least(ending,until_frame,getvariable('horizon')),30) t(frame)
    where sense='los' and not moves
)
select ally_team,frame,tile,sum(metal) hostile,max("range") reach
from observed group by all;

-- Keep contact coordinates from the event only. Never refresh a lost contact
-- from the hidden position stream, or give a radar blip a type.
create or replace temp table memory as
select ally_team,cell(x,z) tile,first_seen as frame,max(first_seen) filter(sense='los') as seen,
    max(first_seen) filter(sense='radar') as radar
from contacts group by all;
create or replace temp table history as
select ally_team,tile,frame,max(seen) over past as seen,max(radar) over past as radar
from memory window past as (partition by ally_team,tile order by frame);
