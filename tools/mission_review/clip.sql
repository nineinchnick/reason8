create or replace temp macro first_tick() as getvariable('clip_start');
create or replace temp macro last_tick() as getvariable('clip_end');
create or replace temp macro player() as getvariable('clip_team');
create or replace temp macro in_window(tick) as tick between first_tick() and last_tick();

create or replace temp table sides as
select t.team,t.ally_team from (select unnest(teams) as t from game) where not t.gaia;

create or replace temp table present as
select u.*,concat(unit_id,'@',from_frame) as key,
       if(u.team=player(),'own',if(a.ally_team=b.ally_team,'ally','enemy')) as side,
       t.class,t.detail,t.metal
from units u join sides a using(team) join sides b on b.team=player()
left join types t using(unit_def)
where match_id=getvariable('clip_match') and u.from_frame<=last_tick()
  and coalesce(u.until_frame,last_tick()+1)>first_tick();

create or replace temp table roster as
select {key:key,id:unit_id,name:unit_def,team:team,side:side,air:coalesce(class='air',false),role:coalesce(detail,class,'other'),
    metal:metal,born:from_frame,gone:coalesce(until_frame,last_tick()+1),ready:finished_frame,
    x:x,z:z,mobile:moves} as record from present;

create or replace temp table tracks as
with points as (
 select unit_id,frame,x,z from positions where match_id=getvariable('clip_match')
 and frame between first_tick()-30 and last_tick()
 union all
 select unit_id,frame,x,z from places where match_id=getvariable('clip_match')
 and frame between first_tick()-30 and last_tick()
)
select {key:p.key,path:list([frame,v.x,v.z] order by frame,v.x,v.z)} as record
from points v join present p using(unit_id)
where p.moves and v.frame>=p.from_frame and v.frame<coalesce(p.until_frame,last_tick()+1)
group by p.key;

create or replace temp table vision as
select {key:p.key,fromTick:s.from_frame,toTick:coalesce(s.until_frame,last_tick()+1),sense:s.sense} as record
from sight s join present p using(unit_id)
where p.side='enemy' and s.match_id=getvariable('clip_match')
 and s.ally_team=(select ally_team from sides where team=player())
 and s.from_frame<=last_tick() and coalesce(s.until_frame,last_tick()+1)>first_tick()
 and s.from_frame<coalesce(p.until_frame,last_tick()+1) and coalesce(s.until_frame,last_tick()+1)>p.from_frame;

create or replace temp table commands as
with selected as (
 select frame,step_index,command,target_unit,target_def,point_x,point_z,shift,unnest(unit_ids) as unit_id
 from steps where match_id=getvariable('clip_match') and player_slot=player() and in_window(frame)
 and origin in ('clicked','formation')
)
select s.*,p.key,p.detail from selected s join present p using(unit_id)
where p.team=player() and s.frame>=p.from_frame and s.frame<coalesce(p.until_frame,last_tick()+1);

create or replace temp table orders as
select {frame:frame,step:step_index,command:command,queued:shift,target:target_unit,name:target_def,
        x:round(point_x),z:round(point_z),units:list(distinct key order by key)} as record
from commands group by frame,step_index,command,shift,target_unit,target_def,point_x,point_z;

create or replace temp table hits as
select {frame:frame,source:attacker,target:unit_id,damage:round(damage),emp:round(paralysis),
        sourceName:attacker_def,targetName:unit_def} as record
from unit_damage where in_window(frame) and (team=player() or attacker_team=player())
 and (damage>0 or paralysis>0);

create or replace temp table losses as
select {frame:frame,id:unit_id,name:unit_def,killer:attacker} as record
from events where kind='destroyed' and in_window(frame) and (team=player() or by_team=player());

create or replace temp table tasks as
select {frame:w.frame,command:w.task,target:w.target_feature,name:f.feature_def,
        x:f.x,z:f.z,units:[p.key]} as record
from work w join present p using(unit_id) join features f on f.match_id=w.match_id
 and w.target_feature=f.feature_id and w.frame>=f.created_frame and w.frame<coalesce(f.destroyed_frame,last_tick()+1)
where w.match_id=getvariable('clip_match') and p.team=player() and in_window(w.frame)
 and w.frame>=p.from_frame and w.frame<coalesce(p.until_frame,last_tick()+1) and w.task='reclaim';

-- Deliberately simple baselines. Repeated attack clicks can be one mission.
create or replace temp table guesses as
with candidates as (
 select c.*,case when c.detail='bomber' then 'Bombing'
                 when t.extractor then 'Raid' end as kind
 from commands c left join types t on t.unit_def=c.target_def
 where c.command in ('ATTACK','AREA_ATTACK')
)
select {kind:kind,'start':frame,'end':frame,units:list(distinct key order by key)} as record
from candidates where kind is not null group by kind,frame,step_index;
