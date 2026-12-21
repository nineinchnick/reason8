-- A player can queue a deep destination and then turn back or lose the group
-- before that leg starts. Look for travel while the destination is still in
-- the engine queue, not just an instruction to append it.
create or replace temp table raid_waypoints as
with commands as (
    select i.*,
           last_value(if(not shift and not inserted,gesture_seq,null) ignore nulls)
               over (by_unit rows unbounded preceding) as anchor,
           min(frame) filter(not shift and not inserted)
               over (by_unit rows between 1 following and unbounded following) as replaced
    from issued i
    where command not in ('UNIT_SET_TARGET','UNIT_SET_TARGET_NO_GROUND')
    window by_unit as (partition by key order by seq)
), waypoints as (
    select c.key,c.frame,c.gesture_seq,c.anchor,c.replaced,c.command_id,
           c.params[1] as x,c.params[3] as z
    from commands c join raid_ground g using(key)
    join raid_orders plan on plan.gesture_seq=c.gesture_seq
    where c.shift and not c.inserted and c.command='MOVE' and plan.deep and g.scout
        and list_contains(plan.members,c.key)
), checked as (
    -- The queue rounds to integers and command coordinates to hundredths.
    select w.*,q.frame as snapshot,
        list_bool_or(list_transform(q.queue,lambda o:
            o.command=w.command_id and abs(o.params[1]-w.x)<=0.505 and abs(o.params[3]-w.z)<=0.505
        )) as present
    from waypoints w join queues q on q.key=w.key and q.frame>=w.frame
        and (w.replaced is null or q.frame<w.replaced)
), retained as (
    select key,frame,gesture_seq,anchor,x,z,replaced,
           min(snapshot) filter(present is not true) as removed
    from checked group by all having min(snapshot)=frame
), points as (
    select record.key as key,pt[1] as tick,pt[2] as x,pt[3] as z
    from tracks,unnest(record.path) u(pt)
), travel as (
    select r.*,p.tick,(p.x-r.x)**2+(p.z-r.z)**2 as distance
    from retained r join points p on p.key=r.key and p.tick>=r.frame
        and (r.removed is null or p.tick<r.removed)
        and (r.replaced is null or p.tick<r.replaced)
    window by_waypoint as (partition by r.key,r.gesture_seq order by p.tick)
    qualify p.tick-lag(p.tick) over by_waypoint=30 and distance<lag(distance) over by_waypoint
)
select * from travel;

with joint as (
    select w.anchor,w.gesture_seq,w.frame,w.tick
    from raid_waypoints w join raid_orders plan using(gesture_seq)
    join raid_orders departure on departure.gesture_seq=w.anchor
    where departure.command in ('MOVE','FIGHT') and departure.members=plan.members
    group by all having count(distinct w.key)>=2
)
select anchor,frame as queued,tick as confirmed from joint
qualify row_number() over(partition by anchor order by tick,gesture_seq)=1
