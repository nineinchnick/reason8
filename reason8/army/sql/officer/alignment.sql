with packets as (
    select team,gesture,unit_id,frame,command,shift,tx,tz
    from read_parquet(getvariable('packets')) where replay=getvariable('replay')
    qualify row_number() over(partition by gesture,unit_id order by seq desc)=1
), samples as (
    from read_parquet(getvariable('sample'))
)
select count(*) as mismatches
from samples s
left join (from read_parquet(getvariable('ownership')) where born<until_frame) life using(unit_id,born)
left join packets prior on prior.gesture=s.task and prior.unit_id=s.unit_id and prior.team=s.team
left join packets followup on followup.gesture=s.gesture and followup.unit_id=s.unit_id
    and followup.team=s.team
where life.until_frame is null or s.frame>=life.until_frame or prior.frame is distinct from s.issued or prior.tx is null or prior.shift
    or s.selected<>(followup.gesture is not null and s.action_frame<=life.until_frame)
    or (s.selected and (
        s.command is distinct from followup.command or s.shift is distinct from followup.shift
        or s.tx is distinct from followup.tx or s.tz is distinct from followup.tz
        or s.action_frame is distinct from followup.frame
    ));
