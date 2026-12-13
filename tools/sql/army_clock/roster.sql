-- A team's ownership runs from from_frame through until_frame - 1.
-- A transferred unit may have finished under its previous owner.
with events as (
    select team, from_frame as frame, 1 as arrivals, 0 as departures,
        0 as completions, 1 as units,
        if(finished_frame < from_frame, 1, 0) as ready
    from lives
    union all
    select team, finished_frame, 0, 0, 1, 0, 1
    from lives
    where finished_frame >= from_frame
        and (until_frame is null or finished_frame < until_frame)
    union all
    select team, until_frame, 0, 1, 0, -1,
        if(finished_frame < until_frame, -1, 0)
    from lives
    where until_frame is not null
), ticks as (
    -- Even an event exactly on an interval boundary belongs to the next input.
    select team as player_slot,
        frame - frame % getvariable('width') + getvariable('width') as start,
        sum(units) as units, sum(ready) as ready, sum(arrivals) as arrivals,
        sum(departures) as departures, sum(completions) as completions,
        max(frame) filter (arrivals > 0) as latest_arrival,
        max(frame) filter (completions > 0) as latest_completion
    from events
    group by team, start
)
select clock.*,
    coalesce(sum(ready) over past,0)::integer as finished,
    coalesce(sum(units-ready) over past,0)::integer as unfinished,
    coalesce(arrivals,0)::integer as arrivals,
    coalesce(departures,0)::integer as departures,
    coalesce(completions,0)::integer as completions,
    clock.start - max(latest_arrival) over past as since_arrival,
    clock.start - max(latest_completion) over past as since_completion
from clock
left join ticks using (player_slot,start)
window past as (
    partition by clock.player_slot order by clock.start
    rows between unbounded preceding and current row
)
order by clock.player_slot, clock.start;
