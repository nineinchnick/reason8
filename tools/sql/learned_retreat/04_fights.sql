-- Include the last two seconds. A pullback at any hit removes the whole fight.
with fights as (
    select game, unit_id, from_frame, episode, map, split, class, cut,
        min(frame) as start_frame,
        min(frame) filter (where if(cut = 0, health_pct <= 80, prediction >= cut)) as fired,
        if(max(death_frame) <= max(frame) + getvariable('risk_frames'),
            max(death_frame), null) as death
    from scored cross join cuts
    group by all
    having not bool_or(position_10s or order_10s)
)
select split, class, cut, map,
    count(*) as fights, count(death) as fatal,
    count(fired) filter (where death is not null) as caught,
    count(fired) filter (where death is null) as false_alarms,
    count(*) filter (where death < start_frame + 15) as died_before_next_check,
    median((death - fired) / 30) as warning_seconds,
    median((fired - start_frame) / 30) filter (where death is not null) as delay_seconds,
    count(*) filter (where death - fired >= 150) / nullif(count(death), 0) as warning_5s,
    count(*) filter (where death - fired >= 300) / nullif(count(death), 0) as warning_10s
from fights
group by grouping sets ((split, class, cut, map), (split, class, cut))
order by split, class, map nulls first, cut desc
