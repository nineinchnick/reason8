-- A ground attack has a place but does not send the unit. An attack on a unit
-- has only its id, so neither kind of destination should count it.
create or replace temp macro last_place(orders, commands) as
    list_filter(orders, lambda item:
        len(item.params) >= 3 and list_contains(commands, item.command)
    )[-1].params;

-- Between two sets, the queue is a slice of the orders appended so far.
-- A head change replaces just the first order until a drop moves the front.
create or replace temp table queue_ends as
with changes as (
    select unit_id, frame, file_row_number, change, dropped, orders,
        countif(change = 'set') over (
            partition by unit_id order by frame, file_row_number
        ) as queue_id
    from army_queues
),
bounds as (
    select *,
        sum(coalesce(dropped, 0)) over history as removed,
        sum(if(change = 'head', 0, len(orders))) over history as appended
    from changes
    window history as (partition by unit_id, queue_id order by frame, file_row_number)
),
batches as (
    select unit_id, queue_id,
        flatten(list(orders order by frame, file_row_number) filter (change <> 'head')) as additions
    from changes
    group by unit_id, queue_id
),
fronts as (
    select *,
        last_value(if(change = 'head', orders, null) ignore nulls) over (
            partition by unit_id, queue_id, removed order by frame, file_row_number
        ) as replacement
    from bounds
    qualify row_number() over (partition by unit_id, frame order by file_row_number desc) = 1
),
queues as (
    select unit_id, frame,
        if(replacement is null, additions[removed + 1:appended],
            list_concat(replacement, additions[removed + 2:appended])) as orders
    from fronts
    join batches using (unit_id, queue_id)
),
destinations as (
    select unit_id, frame,
        last_place(orders, getvariable('place_commands')) as endpoint,
        last_place(orders, getvariable('send_commands')) as sent
    from queues
)
select unit_id, frame,
    endpoint[1]::float as end_x, endpoint[3]::float as end_z,
    sent[1]::float as sent_x, sent[3]::float as sent_z
from destinations
order by unit_id, frame;
