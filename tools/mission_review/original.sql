-- An end-of-frame queue cannot show commands overwritten in that frame.
-- Keep packet order and the full addressed selection, even stale IDs.
create or replace temp table issued as
with expanded as (
    select seq,frame,gesture_seq,command,command_id,params,shift,inserted,
           insert_position,insert_options,unnest(unit_ids) as unit_id
    from packets where player_slot=player()
)
select e.*,p.key,r.targets,m.x,m.z
from expanded e join replay_commands r using(seq)
join present p on p.unit_id=e.unit_id and p.side='own'
    and greatest(0,e.frame-1)>=p.from_frame and e.frame<=coalesce(p.until_frame,last_tick())
left join move_points m on m.seq=e.seq and m.unit_id=e.unit_id;

-- A transferred unit may still have the queue it had before the transfer.
-- Keep earlier snapshots only within the same engine unit's lifetime.
create or replace temp table queues as
with owned as (
    select p.key,p.unit_id,p.until_frame,coalesce(e.frame,p.from_frame) as created
    from present p asof left join (select * from events where kind='created') e
        on p.unit_id=e.unit_id and p.from_frame>=e.frame
    where p.side='own'
)
select p.key,q.frame,q.queue from owned p join snapshots q using(unit_id)
where q.frame>=p.created and q.frame<=coalesce(p.until_frame,last_tick());

create or replace temp table original_orders as
with recipients as (
    select i.*,q.frame as prior,q.queue
    from issued i asof left join queues q on q.key=i.key and q.frame<i.frame
    where in_window(i.frame)
)
select {frame:frame,units:list(distinct key order by key),
        orders:list({seq:seq,gesture:gesture_seq,selection:targets,key:key,
                     command:command,params:params,queued:shift,x:x,z:z,
                     inserted:inserted,insertPosition:insert_position,
                     byIndex:(insert_options & getvariable('insert_alt'))<>0,
                     prior:prior,queue:queue} order by seq,key)} as record
from recipients group by frame;

-- Compare the last pre-completion move with the destination actually queued
-- at completion. Factory rally points allow the engine's positive x/z offset
-- up to 2*pi. Queue coordinates round to integers, replay points to hundredths.
create or replace temp table starts as
with completed as (
    select p.key,p.finished_frame,q.queue[-1] as destination,f.unit_id as factory,f.from_frame
    from present p join queues q on q.key=p.key and q.frame=p.finished_frame
    join events e on e.kind='created' and e.unit_id=p.unit_id and e.frame=p.from_frame and e.team=p.team
    left join history f on f.team=p.team and f.unit_id=e.builder and f.class='factory'
        and f.from_frame<=p.from_frame and coalesce(f.until_frame,last_tick()+1)>p.from_frame
    where p.side='own'
), direct as (
    select c.*,i.frame as ordered,i.command_id,i.params
    from completed c left join issued i on c.key=i.key and i.frame<c.finished_frame
    qualify row_number() over(partition by c.key order by i.seq desc)=1
), candidates as (
    select d.key,d.destination,d.ordered is null as rally,coalesce(d.ordered,r.frame) as frame,
           coalesce(d.command_id,r.command_id) as command_id,coalesce(d.params,r.params) as params
    from direct d left join replay_commands r on d.ordered is null and r.team=player()
        and list_contains(r.targets,d.factory) and r.command='MOVE' and r.via='COMMAND'
        and r.frame>d.from_frame and r.frame<d.finished_frame
    qualify row_number() over(partition by d.key order by r.seq desc)=1
)
select key,{destination:destination,frame:frame,source:
    case when destination.command=command_id and len(params)=len(destination.params)
        and list_bool_and(list_transform(params,lambda x,i:
            destination.params[i]-x::double between -0.505 and
                0.505+if(rally and i in (1,3),2*pi(),0)))
        then if(rally,'factory','direct') else 'unknown' end} as record
from candidates;

-- Only extend the spectator log for targets this player attacked.
create or replace temp table ally_kills as
select {frame:e.frame,id:e.unit_id,name:e.unit_def,killer:e.attacker,ally:e.by_team} as record
from events e join sides s on s.team=e.by_team
where e.kind='destroyed' and in_window(e.frame) and e.by_team<>player()
    and s.ally_team=(select ally_team from sides where team=player())
    and exists (
        select 1 from issued i join present p on p.unit_id=i.params[1] and p.side='enemy'
        where i.command='ATTACK' and len(i.params)=1 and i.frame>p.from_frame and i.frame<=e.frame
            and p.unit_id=e.unit_id and p.until_frame=e.frame
    );
