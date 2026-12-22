create or replace temp table orders as
select p.*,l.born, (p.frame-1)//30*30 as tick
from packets p join lives l using(unit_id,team)
where p.frame>l.born and p.frame<=l.until_frame and fighter and not ai
    and p.frame<=getvariable('horizon')
qualify row_number() over(partition by gesture,unit_id order by seq desc)=1;

-- An assignment lasts until the next unqueued destination for that member.
-- The replacing gesture is a label for the old assignment, never its input.
create or replace temp table tasks as
select unit_id,born,gesture as task,frame as issued,
    avg(tx) over(partition by gesture)::float gx,avg(tz) over(partition by gesture)::float gz,
    lead(gesture,1,2147483647) over history as replaced,
    lead(frame,1,2147483647) over history as replaced_at
from orders where tx is not null and not shift
window history as (partition by unit_id,born order by gesture);

create or replace temp table members as
select a.unit_id,a.born,a.frame,t.task,t.issued,t.gx,t.gz,t.replaced
from army a join tasks t using(unit_id,born)
where t.issued<=a.frame+30 and t.replaced_at>a.frame;

create or replace temp table actions as
select distinct m.task,m.frame,o.gesture,o.frame as action_frame,o.command,o.shift
from members m join orders o using(unit_id,born)
where o.tick=m.frame and o.gesture>m.task and o.gesture<=m.replaced;

create or replace temp table decisions as
select m.* exclude(replaced),a.gesture,a.action_frame,a.command,a.shift,o.unit_id is not null as selected,o.tx,o.tz
from members m left join actions a using(task,frame)
left join orders o on o.gesture=a.gesture and o.unit_id=m.unit_id and o.born=m.born
where (a.gesture is null and m.issued<=m.frame) or a.gesture<=m.replaced;
