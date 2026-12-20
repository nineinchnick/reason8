-- A reference label describes the marked interval. An order describes one gesture
-- inside it. Keep them separate so a move inside a raid does not label its intent.
with candidates as (
    select record as issued, record.frame-1 as before_frame
    from orders
    where record.frame between getvariable('scout_start') and getvariable('scout_end')
        and record.frame>first_tick()
        and list_has_any(record.units, getvariable('scout_members'))
), scout_orders as (
    select c.issued,c.before_frame
    from candidates c
    where not exists (
        select 1
        from unnest(c.issued.units) as selection(key)
        left join present p on selection.key=p.key and p.side='own'
            and p.from_frame<=c.before_frame and p.finished_frame<=c.before_frame
            and (p.until_frame is null or c.before_frame<p.until_frame)
        left join types t using(unit_def)
        where not coalesce(p.moves and t.class='scout' and t.range>0,false)
    )
), sampled_positions as (
    select t.record.key,unnest(t.record.path) as point
    from tracks t
), ready_scouts as (
    select f.before_frame,p.key,p.unit_def,max(pos.point) as last_position
    from (select distinct before_frame from scout_orders) f
    join present p on p.side='own' and p.moves and p.from_frame<=f.before_frame
        and p.finished_frame<=f.before_frame
        and (p.until_frame is null or f.before_frame<p.until_frame)
    join types t on t.unit_def=p.unit_def and t.class='scout' and t.range>0
    left join sampled_positions pos on pos.key=p.key and pos.point[1]<=f.before_frame
    group by f.before_frame,p.key,p.unit_def
), available as (
    select before_frame,list({key:key,unit_def:unit_def,position_frame:last_position[1],
        x:last_position[2],z:last_position[3]} order by key) as scouts
    from ready_scouts
    group by before_frame
), contacts as (
    select f.before_frame,p.key,p.unit_def,t.class,p.moves,p.x,p.z,
        coalesce(p.finished_frame<=f.before_frame,false) as finished,
        coalesce(t.extractor,false) as extractor,max(pos.point) as last_position
    from available f
    join vision v on v.record.sense='los'
        and v.record.fromTick<=f.before_frame and f.before_frame<v.record.toTick
    join present p on p.key=v.record.key and p.from_frame<=f.before_frame
        and (p.until_frame is null or f.before_frame<p.until_frame)
    join types t on t.unit_def=p.unit_def
    left join sampled_positions pos on p.moves and pos.key=p.key
        and pos.point[1] between v.record.fromTick and f.before_frame
    where t.extractor or t.class='defence' or (p.moves and t.range>0)
    group by all
), visible as (
    select before_frame,
        list({key:key,unit_def:unit_def,role:if(extractor,'extractor',class),x:x,z:z,
            finished:finished} order by key) filter(not moves) as buildings,
        list({key:key,unit_def:unit_def,position_frame:last_position[1],x:last_position[2],
            z:last_position[3]} order by key) filter(moves) as mobile
    from contacts
    group by before_frame
)
select {
    before_frame:o.before_frame,
    finished_ground_scouts:a.scouts,
    visible_buildings:coalesce(v.buildings,[]),
    visible_armed_mobile:coalesce(v.mobile,[]),
    issued:o.issued,
    enemy_target_in_los:case when o.issued.target is not null then exists (
        select 1 from vision v join present p on p.key=v.record.key
        where p.unit_id=o.issued.target and v.record.sense='los'
            and p.from_frame<=o.before_frame
            and (p.until_frame is null or o.before_frame<p.until_frame)
            and v.record.fromTick<=o.before_frame and o.before_frame<v.record.toTick
    ) end
} as record
from scout_orders o join available a using(before_frame)
left join visible v using(before_frame)
order by o.issued.frame,o.issued.step,o.issued.units;
