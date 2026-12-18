-- Every unit's lives and owners, from ``events`` (the life events in the order written:
-- event_order, frame, kind, unit_id, unit_def, team, x, z) and `last_frame`.
--
-- ``lives``: one row per life of a unit id, from its created event to the event that ends
-- it (``ended``: destroyed, or null when it stood at the game's end, `last_frame` + 1).
-- ``ownership``: one row per owner of a life, from its created or given event until the
-- next event of the life that ends it: the frame before a gift or capture, which belongs
-- to the new owner alone, or the frame of its destruction, which belongs to the owner.
-- ``structures``: one row per owner of a finished structure, from when it was finished or
-- given to that owner until it was given away (the frame before) or destroyed.
create or replace temp table life_events as
select
    *,
    sum(if(kind = 'created', 1, 0)) over (partition by unit_id order by event_order) as life
from events;

create or replace temp table lives as
select
    unit_id,
    life,
    arg_min(unit_def, event_order) as unit_def,
    arg_min(x, event_order) as x,
    arg_min(z, event_order) as z,
    min(frame) as created_frame,
    min(frame) filter (where kind = 'finished') as finished_frame,
    coalesce(min(frame) filter (where kind = 'destroyed'), getvariable('last_frame') + 1)
        as end_frame,
    if(bool_or(kind = 'destroyed'), 'destroyed', null) as ended
from life_events
where life > 0
group by all;

create or replace temp table ownership as
with changes as (
    select
        unit_id,
        life,
        kind,
        team,
        frame,
        lead(frame) over (partition by unit_id, life order by event_order) as next_frame,
        lead(kind) over (partition by unit_id, life order by event_order) as next_kind,
        lag(team) over (partition by unit_id, life order by event_order) as previous_team
    from life_events
    where life > 0 and kind in ('created', 'given', 'destroyed')
)
select
    change.unit_id,
    change.life,
    change.team,
    life.unit_def,
    change.kind as started_by,
    if(change.kind = 'given', change.previous_team, null) as from_team,
    change.frame as from_frame,
    case
        when change.next_kind = 'given' then change.next_frame - 1
        else coalesce(change.next_frame, getvariable('last_frame') + 1)
    end as until_frame
from changes as change
join lives as life using (unit_id, life)
where change.kind in ('created', 'given');

create or replace temp table structures as
select
    owner.unit_id,
    owner.life,
    owner.team,
    owner.unit_def,
    life.x,
    life.z,
    greatest(owner.from_frame, life.finished_frame) as from_frame,
    owner.until_frame
from ownership as owner
join lives as life using (unit_id, life)
join unit_kinds as kind on kind.unit_def = owner.unit_def
where kind.static
    and life.finished_frame is not null
    and life.finished_frame <= owner.until_frame;
