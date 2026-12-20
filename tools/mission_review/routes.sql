create or replace temp table lives as
select u.*,concat(unit_id,'@',from_frame) as key,t.class,
       coalesce(until_frame,getvariable('end_frame')+1) as gone
from units u left join types t using(unit_def)
where match_id=getvariable('match_id') and team=getvariable('team');

create or replace temp table packets as
with addressed as (
    select c.frame,c.seq,c.command,c.inserted,
           if(c.via='COMMAND',coalesce(s.frame,0),c.frame) as selected,
           c.team=getvariable('team') and
               (c.via='COMMAND' or (c.ai=255 and (c.options&16)>0)) as manual,
           {frame:c.frame,seq:c.seq,command:c.command,id:c.command_id,
            shift:(c.options&32)>0,params:c.params} as packet,
           unnest(if(c.via='COMMAND',s.units,c.units)) as unit_id
    from commands c asof left join selections s on c.player=s.player and c.seq>s.seq
)
select l.key,a.* from addressed a join lives l using(unit_id)
where a.selected>=l.from_frame and a.frame<l.gone;

create or replace temp table products as
with factories as (
    select l.*,d.build_options from lives l
    join (select unnest(unit_defs) as d from game) on l.unit_def=d.name where d.static
), births as (
    select * from events where kind='created'
    qualify count(*) over (partition by unit_id,frame)=1
)
select u.*,f.key as factory,f.gone as factory_end
from lives u left join births e on e.unit_id=u.unit_id and e.frame=u.from_frame
    and e.team=u.team and e.unit_def=u.unit_def
left join factories f on f.unit_id=e.builder and f.from_frame<=e.frame
    and f.gone>u.finished_frame and list_contains(f.build_options,u.unit_def)
where u.class in ('scout','raider','assault','artillery','support','antiair')
    and u.finished_frame>=u.from_frame and u.finished_frame<u.gone;

create or replace temp table changes as
with revisions as (
    select *,countif(not packet.shift or inserted or command='REMOVE') over (
        partition by key order by frame,seq
    ) as revision
    from packets where key in (select factory from products)
        and command in ('MOVE','STOP','REMOVE','PATROL','FIGHT','GUARD','ATTACK')
)
select key as factory,frame as issued,seq,list(packet) over history as route,
       bool_or(inserted or command='REMOVE' or manual is not true) over history as edited
from revisions
window history as (partition by key,revision order by frame,seq)
qualify row_number() over (partition by key,frame order by seq desc)=1;

create or replace temp table evidence as
with initial as (
    select p.*,q.frame as observed,q.team as queue_team,q.change,q.orders,
           count(*) over (partition by key,q.frame) as readings
    from products p left join army_queues q on p.unit_id=q.unit_id
        and q.frame between p.finished_frame and p.finished_frame+1 and q.frame<p.gone
    qualify row_number() over (partition by key order by q.frame)=1
), firsts as (
    select key,min(frame) as first_packet,
           first(packet order by frame,seq) filter(manual) as direct
    from packets group by key
), destinations as (
    select *,list_position(list_transform(route,lambda p:p.id),15) as patrol
    from changes
)
select i.*,c.* exclude(factory),p.first_packet,p.direct,
       -- The engine inserts a return point before the first patrol.
       case when patrol>1 and route[patrol-1].id=10 and len(orders)=len(route)+2
                 and orders[patrol].command=10 and orders[patrol+1].command=15
                 and orders[patrol+1].params=orders[patrol].params
            then list_concat(orders[2:patrol],orders[patrol+2:])
            else orders[2:] end as following
from initial i left join firsts p using(key)
asof left join destinations c on i.factory=c.factory and coalesce(i.observed,i.finished_frame)>=c.issued;

-- Recoil offsets MOVE x and z independently by [0,2*pi]. The replay
-- rounds to hundredths and the queue to integers.
create or replace temp macro matches_packet(packet,actual) as (
    packet.id=actual.command and len(packet.params)=len(actual.params)
    and list_bool_and(list_transform(packet.params,lambda x,axis:
        case when packet.id=10 and axis in (1,3)
             then actual.params[axis]-x::double between -0.505 and 2*pi()+0.505
             else abs(actual.params[axis]-x::double)<=0.505 end is true))
);

with checked as (
    select *,case
        when factory is null or factory_end<=observed then 'no stable factory link'
        when observed is null then 'no completion queue'
        when readings<>1 or queue_team is distinct from team then 'disputed completion queue'
        when first_packet<=observed then 'unit order at or before queue snapshot'
        when issued is null then 'no recorded factory destination'
        when issued>=finished_frame then 'factory change at completion'
        when (change='set' and orders[1].command=10
            and len(orders[1].params)=3) is not true then 'unclear exit'
        when edited or len(route)<>len(following) or not list_bool_and(
            list_transform(route,lambda p,n:coalesce(matches_packet(p,following[n]),false))
        ) then 'unresolved factory sequence'
        when not list_bool_or(list_transform(route,lambda p:p.id in (10,15,16,20)
            and len(p.params)>=3)) then 'unit target only'
    end as reason
    from evidence
)
select reason,if(reason is null,factory,null) as source,if(reason is null,seq,null) as revision,
       {key:key,name:unit_def,finished:finished_frame,direct:direct,
        route:route,observed:observed,orders:orders} as unit
from checked order by reason nulls first,source,revision,finished_frame,key;
