-- The viewer's own units and structures hurt in the `recent_hurt_frames` up to the moment
-- (`ArmyView.hurt`), one row per time. `hurt_order` is the event's place in the hurt table.
create or replace temp table view_hurt as
select
    moments.match_id,
    moments.frame,
    moments.team,
    hurt.unit_id::integer as unit_id,
    coalesce(class_numbers.class_index, getvariable('other_class'))::smallint as class,
    hurt.x::float as x,
    hurt.z::float as z,
    (moments.frame - hurt.frame)::integer as age,
    hurt.how = 'lost' as lost,
    hurt.moves,
    hurt.hurt_order
from moments
join hurt
    on hurt.match_id = moments.match_id
    and hurt.team = moments.team
    and hurt.frame > moments.frame - getvariable('recent_hurt_frames')
    and hurt.frame <= moments.frame
left join class_numbers on class_numbers.class = hurt.class;
