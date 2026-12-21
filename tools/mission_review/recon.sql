-- A scout close enough to see midfield might also be holding the line.
-- This is a geometric opportunity, not a reconstruction of terrain occlusion.
create or replace temp table recon_path as
with points as (
    select record.key as key,pt[1] as tick,pt[2] as x,pt[3] as z
    from tracks,unnest(record.path) as u(pt)
)
select key,tick,x,z,sight,progress(d,x,z) as depth,
       depth*sqrt(d.dx**2+d.dz**2)>=-sight as covers_front
from points join raid_ground using(key) join types using(unit_def) cross join raid_direction d
where scout and tick>=finished_frame and in_window(tick);

-- A queued destination is evidence only for the scouts that actually moved
-- toward it before replacement. The earlier order can be a factory rally.
create or replace temp table recon_moves as
with recipients as (
    select frame,gesture_seq,command,shift,unnest(members) as key,travel,
           advancing,across,deep,inward
    from raid_orders
), followed as (
    select key,gesture_seq,min(tick) as proof from raid_waypoints group by all
)
select key,frame,gesture_seq,across,advancing,inward,shift,
       list_filter(travel,lambda p:p.key=key)[1].since as moving_since,
       command in ('STOP','GUARD','WAIT','PATROL') as reassigned,
       case when deep and advancing then if(shift,proof,frame) end as witness
from recipients join raid_ground using(key) left join followed using(key,gesture_seq)
where scout and (not shift or proof is not null);

-- Date each advance from its own departure. An earlier move across midfield
-- before a withdrawal cannot move the beginning of a later trip back in time.
create or replace temp table recon_legs as
with legs as (
    select *,sum(if(inward or reassigned,1,0)) over by_unit as leg
    from recon_moves
    window by_unit as (partition by key order by frame,gesture_seq)
), attempts as (
    select key,leg,min(frame) filter(across and advancing) as crossing,
           first(moving_since order by frame,gesture_seq) filter(across and advancing) as moving_since,
           first(gesture_seq order by frame,gesture_seq) filter(witness is not null) as first_order,
           min(witness) as evidence,max(witness) as last_evidence
    from legs group by all having evidence is not null
), departures as (
    select a.key,a.leg,a.first_order,a.evidence,a.last_evidence,
           least(a.crossing,min(m.frame) filter(m.frame>=a.moving_since)) as departure,
           list_sort(list_distinct(flatten(list(o.members) filter(m.across)))) as members
    from attempts a join legs m using(key,leg) join raid_orders o using(gesture_seq)
    where m.advancing and m.frame<=a.evidence
    group by a.key,a.leg,a.first_order,a.evidence,a.last_evidence,a.crossing
), bounds as (
    select a.*,min(m.frame) filter(m.inward) as turn,
           min(m.frame) filter(m.reassigned) as reassigned,
           min(m.frame) filter(m.witness is not null) as next_run
    from departures a left join recon_moves m on m.key=a.key and m.frame>a.last_evidence
    group by all
), returns as (
    select b.*,least(min(p.tick),min(b.reassigned),min(b.next_run)-1,min(g.until_frame),last_tick()) as ending
    from bounds b join raid_ground g using(key)
    left join recon_path p on p.key=b.key and p.tick>=b.turn and p.depth<=0
    group by all
)
select row_number() over(order by departure,r.key,leg) as id,
       r.key,departure,ending,first_order,evidence,members,
       (select max(p.depth) from recon_path p
        where p.key=r.key and p.tick between departure and ending) as furthest
from returns r;

-- Shared direction alone is weak. Separately ordered scouts must have
-- overlapping sight circles during the same crossing. The trailing scout can
-- still be on the near side when the leader crosses.
create or replace temp table recon_links as
with crossing as (
    select id,tick,x,z,sight,depth from recon_legs join recon_path using(key)
    where covers_front and tick between departure and ending
    qualify depth>lag(depth) over(partition by id order by tick)
)
select a.id as lhs,b.id as rhs from recon_legs a join recon_legs b using(first_order)
where a.id<b.id
union
select a.id,b.id from crossing a join crossing b using(tick)
where a.id<b.id and greatest(a.depth,b.depth)>0 and (a.x-b.x)**2+(a.z-b.z)**2<=(a.sight+b.sight)**2;

-- Surface front coverage separately so reinforcement, pushes and defence
-- stay visible as competing explanations. Never score these as known jobs.
with front as (
    select p.key,p.tick,p.tick-30*row_number() over(partition by p.key order by p.tick) as run
    from recon_path p anti join recon_legs r on r.key=p.key and p.tick between r.departure and r.ending
    where p.covers_front
)
select key,min(tick) as first_tick,max(tick) as last_tick
from front group by key,run order by first_tick,key;
