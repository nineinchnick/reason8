-- Keep all missions until each destruction event has one set of claimants.
create or replace temp table members as
with marked as (
    select number, m.start as first_frame, m.end as last_frame, unnest(m.units) as key
    from unnest(getvariable('missions')) with ordinality as marks(m,number)
)
select m.*,p.unit_id,p.unit_def,p.from_frame,p.finished_frame,p.until_frame,p.metal
from marked m left join present p on m.key=p.key and p.side='own'
    and p.from_frame<=last_frame and (p.until_frame is null or p.until_frame>first_frame);

select error('Duplicate destruction for unit ' || unit_id || ' at frame ' || frame)
from events where kind='destroyed' group by frame,unit_id having count(*)>1;
select error('Unknown participant or wrong ownership interval: ' || key)
from members where unit_id is null;
select case when sampled='frame_end' and damage_frames=30 and attackers='last_attacker'
    then true else error('Unsupported replay damage clock or source') end from game;

create or replace temp table participants as
select * from members where number=getvariable('selected_mission');

-- The viewer omits lives that end on the first frame. The destruction
-- event on that frame still belongs to the inclusive mission interval.
create or replace temp table ownership as
select u.unit_id,u.team,u.unit_def,u.from_frame,u.finished_frame,u.until_frame,
       concat(u.unit_id,'@',u.from_frame) as key,t.metal,
       if(u.team=player(),'own',if(a.ally_team=b.ally_team,'ally','enemy')) as side
from units u join sides a using(team) join sides b on b.team=player()
left join types t using(unit_def)
where u.match_id=getvariable('clip_match');

create or replace temp table deaths as
with claims as (
    select e.frame,e.unit_id,e.unit_def,e.team,e.by_team,e.attacker,e.weapon_def,
           e.reclaimed,e.built,p.side,p.key,p.from_frame,p.finished_frame,p.metal,
           list(distinct m.number order by m.number) as missions,
           bool_or(e.frame in (m.from_frame,m.until_frame)) as at_member_boundary
    from events e left join ownership p on e.unit_id=p.unit_id and e.team=p.team
        and e.unit_def=p.unit_def and e.frame=p.until_frame
    join members m on e.frame between m.first_frame and m.last_frame
        and m.from_frame<=e.frame and (m.until_frame is null or m.until_frame>=e.frame)
        and ((p.side='own' and p.key=m.key)
             or (p.key is null and e.team=player() and e.unit_id=m.unit_id)
             or ((p.side='enemy' or p.side is null) and e.by_team=player() and e.attacker=m.unit_id))
    where e.kind='destroyed'
    group by all
)
select *,case when len(missions)>1 then 'overlap'
              when key is null then 'missing victim history'
              when reclaimed or weapon_def in (-12,-16,-19,-20) then 'reclaimed'
              when not coalesce(built or finished_frame<=frame,false) then 'unfinished'
              when metal is null then 'unpriced'
              when side='own' then 'own'
              when at_member_boundary then 'killer boundary'
              when weapon_def is null or weapon_def<0 then 'nonweapon'
         end as exclusion_or_cost
from claims where list_contains(missions,getvariable('selected_mission'));

-- Check the whole victim history, including reports under earlier owners.
-- A report covers (tick-30,tick]. If the ID is reused in the report
-- containing the death, the callbacks cannot be split between the lives.
create or replace temp table sources as
with births as (
    select unit_id,frame as born,lead(frame) over (partition by unit_id order by frame) as next_birth
    from events where kind='created'
), damage as (
    select v.frame,v.unit_id,v.attacker as killer,d.frame as tick,d.frame-30 as lo,
           least(d.frame,v.frame) as hi,d.attacker,d.attacker_team,d.attacker_def,
           d.team,d.unit_def,d.hits,d.damage,
           b.born is null or coalesce(b.next_birth<=d.frame,false)
               or d.team is distinct from v.team or d.unit_def is distinct from v.unit_def
               or d.frame-30<v.from_frame as victim_boundary
    from deaths v asof left join births b on b.unit_id=v.unit_id and v.from_frame>=b.born
    join unit_damage d on d.unit_id=v.unit_id and d.damage>0
    where v.exclusion_or_cost is null and (b.born is null or d.frame>=b.born)
      and (b.next_birth is null or d.frame<b.next_birth or d.frame-30<v.frame)
)
select d.*,a.key as source,
       case when victim_boundary or lo>=d.frame then 'victim history'
            when d.attacker is null or d.attacker<0 then 'anonymous'
            when tick%30<>0 or a.key is null or b.born is null
                or b.born>a.from_frame or b.next_birth<=tick
                or a.finished_frame is null or a.finished_frame>lo then 'source history'
            when a.until_frame<=hi and (died.frame is null or exists (
                select 1 from ownership other where other.unit_id=a.unit_id
                    and other.key<>a.key and other.from_frame between lo+1 and hi
            )) then 'ownership change'
            when a.side='enemy' then 'victim side'
            when m.key is null then 'other attacker'
            when lo+1<m.first_frame then 'before mission'
            when a.until_frame<=hi then 'participant died in sample'
            else 'participant' end as reason
from damage d asof left join births b on b.unit_id=d.attacker and d.lo>=b.born
left join ownership a on a.unit_id=d.attacker and a.team=d.attacker_team
    and a.unit_def=d.attacker_def and a.from_frame<=lo and (a.until_frame is null or a.until_frame>lo)
left join participants m on m.key=a.key
left join events died on died.kind='destroyed' and died.unit_id=a.unit_id
    and died.team=a.team and died.unit_def=a.unit_def and died.frame=a.until_frame;

with audit as (
    select frame,unit_id,
        count(*) filter(tick>=frame and attacker=killer
            and reason='participant') as final_matches,
        bool_or(reason='other attacker') as shared,
        bool_or(reason not in ('participant','participant died in sample','other attacker')) as uncertain,
        list({tick:tick,victim_team:team,attacker_team:attacker_team,
              attacker:attacker,source:source,
              reason:reason,hits:hits,damage:damage}
             order by tick,attacker_team,attacker,attacker_def,team,unit_def,hits,damage) as reports
    from sources group by frame,unit_id
), ledger as (
    select d.* exclude(exclusion_or_cost,at_member_boundary),a.reports,a.final_matches,
        case when d.exclusion_or_cost is not null then d.exclusion_or_cost
             when a.final_matches is distinct from 1 or a.uncertain then 'uncertain'
             when a.shared then 'shared'
             else 'participants_only' end as category
    from deaths d left join audit a using(frame,unit_id)
)
select {replay:replay,complete:complete,last_frame:last_frame,
    participants:array(select {key:key,unit_def:unit_def,metal:metal,ready:finished_frame,
        left_at:if(until_frame<=p.last_frame,until_frame,null)} from participants p order by key),
    orders:array(select record from orders where exists (
        select 1 from participants p where record.frame between p.first_frame and p.last_frame
        and list_contains(record.units,p.key)) order by record.frame,record.step),
    deaths:array(select l from ledger l order by frame,unit_id)}
from game;
