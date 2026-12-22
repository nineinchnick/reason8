select count(*) as members, count(distinct (task,frame,gesture)) as decisions,
    countif(gesture is null) as quiet, countif(death) as deaths,
    countif(selected) as selected_members, countif(tx is not null) as destinations,
    countif(
        born>frame or issued<=born or queue_age<0 or sight_age<0 or radar_age<0
        or (gesture is null and (issued>frame or selected or command is not null))
        or (gesture is not null and (gesture<=task or action_frame<=frame or
            action_frame>frame+30 or issued>action_frame or command is null))
        or ((tx is null)<>(tz is null)) or (tx is not null and not selected)
        or not isfinite(gx) or not isfinite(gz)
    ) as invalid,
    count(*)-count(distinct (task,frame,gesture,unit_id)) as duplicates
from read_parquet(getvariable('sample'))
