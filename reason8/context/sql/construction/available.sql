-- A finish or gift can add a constructor to a team. Find the first event that
-- takes it away from that team, even when several events share a frame.
create temp table receipts as
select
    arrival.event_order,
    arrival.frame,
    arrival.kind,
    arrival.team,
    arrival.unit_id,
    departure.event_order as departure_order,
    departure.frame as until_frame
from changes as arrival
asof left join (
    select
        event_order,
        frame,
        unit_id,
        case when kind = 'given' then from_team else team end as team
    from changes
    where kind in ('given', 'destroyed')
) as departure
    on arrival.unit_id = departure.unit_id
    and arrival.team = departure.team
    and arrival.event_order < departure.event_order
where arrival.kind in ('finished', 'given');

-- Only a finish starts a life. Follow that team's outgoing gift to the next
-- owner, carrying the original identity. A duplicate gift or one before
-- completion has no corresponding departure and cannot start a stretch.
with recursive ownership as (
    select
        event_order, frame, team, unit_id, event_order as finish_order,
        departure_order, until_frame
    from receipts
    where kind = 'finished'

    union all

    select
        gift.event_order, gift.frame, gift.team, gift.unit_id, owner.finish_order,
        gift.departure_order, gift.until_frame
    from ownership as owner
    join receipts as gift on gift.event_order = owner.departure_order
)

-- A command sees the previous frame. A repeated finish updates the unit's
-- identity but keeps its original place in the team's list.
select moments.frame, moments.team, max(finish_order) as finish_order
from moments
join ownership on moments.team = ownership.team
    and moments.frame > ownership.frame
    and (moments.frame <= ownership.until_frame or ownership.until_frame is null)
group by moments.frame, moments.team, ownership.unit_id
order by moments.frame, moments.team, min(event_order);
