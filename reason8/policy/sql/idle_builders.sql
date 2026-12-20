-- The stretches each of a game's mobile builders stood idle, from its state's events and
-- queues: a builder is idle from an idle line or from its queue being emptied, until its
-- queue gets a command again, it is given away, it dies or the game's state ends. A
-- finished builder starts busy. A given builder keeps its queue, so the new owner gets
-- it as the giver left it: idle when the giver's last change before the gift left it
-- idle, though the engine sends no idle line for the gift. A builder given before it is
-- finished stands idle only from then. In a frame with an idle line and a queue change
-- the change comes after the line, and of several changes the last one counts: a
-- command is carried out after the frame it is recorded in.
--
-- A unit id is used again after a unit dies, so every history is read within one life
-- of the unit: from its created event, or its finished event when none came, to its
-- destroyed event.
--
-- A queue line counts only when the player's command could have caused it: synced Lua
-- such as BAR's "Builder buggeroff" gives idle builders orders no replay packet holds,
-- the state export writes the queues they make, and the bot's library is never told of
-- them. So a line that makes an empty queue nonempty, and the lines after it until the
-- queue is empty again, count only from the first that has a command of the replay to
-- the unit in its frame or up to `command_frames` before (`game_commands`), or that
-- comes within `arrival_frames` after the unit's finished or given event, when a
-- factory's orders arrive. A line that shortens the queue counts with them. The line
-- that empties the queue counts when a command caused it or the lines before it, or
-- when it follows no line that filled the queue: emptying a queue no command filled
-- tells the player nothing, though the idle line that may come with it still counts.
create or replace temp table idle_builder_stretches as
with event_lives as (
    select
        *,
        sum(begins::integer) over (
            partition by unit_id order by frame, event_order
        ) as life
    from (
        select
            *,
            kind = 'created'
            or (
                kind = 'finished'
                and coalesce(
                    lag(kind) over (partition by unit_id order by frame, event_order)
                    = 'destroyed',
                    true
                )
            ) as begins
        from game_events
    )
),

lives as (
    select unit_id, life, min(frame) as from_frame
    from event_lives
    group by unit_id, life
),

queue_lives as (
    select
        queue.unit_id,
        coalesce(life.life, 0) as life,
        queue.frame,
        -- Leave room before each change for the idle callback in queue_changes.
        queue.queue_order::bigint * 2 as queue_order,
        queue.empty,
        queue.new_lone_move
    from game_queues as queue
    asof left join lives as life
        on life.unit_id = queue.unit_id and life.from_frame <= queue.frame
),

queue_changes as (
    -- The idle callback saw an empty queue, but by the end of the frame the
    -- engine may have moved the builder out of a factory exit. Restore the
    -- empty queue immediately before the move so it needs its own command or
    -- arrival, even when the export wrote it as a replacement for a repair.
    select unit_id, life, frame, queue_order, empty, new_lone_move from queue_lives
    union all
    select unit_id, life, frame, queue_order - 1, true, false
    from queue_lives as queue
    where queue.new_lone_move and exists (
        select 1
        from event_lives as event
        where event.unit_id = queue.unit_id and event.life = queue.life
            and event.frame = queue.frame and event.kind = 'idle'
    )
),

queue_runs as (
    -- runs of a unit's queue lines within a life, each from one that fills an empty
    -- queue: the line that empties the queue ends its run
    select
        *,
        coalesce(
            sum(empty::integer) over (
                partition by unit_id, life
                order by queue_order
                rows between unbounded preceding and 1 preceding
            ),
            0
        ) as run
    from queue_changes
),

caused as (
    select
        queue.*,
        exists (
            select 1
            from game_commands as command
            where
                command.unit_id = queue.unit_id
                -- A repair or cancellation can coincide with a move the engine
                -- issued. Only a move command can explain a fresh lone move.
                and (not queue.new_lone_move or command.has_move)
                and command.frame between queue.frame - getvariable('command_frames')
                and queue.frame
        )
        or exists (
            select 1
            from event_lives as event
            where
                event.unit_id = queue.unit_id
                and event.life = queue.life
                and event.kind in ('finished', 'given')
                and queue.frame between event.frame
                and event.frame + getvariable('arrival_frames')
        ) as by_player
    from queue_runs as queue
),

counted_queues as (
    -- a run's lines before the one that empties the queue all fill or shorten it
    select unit_id, life, frame, queue_order, empty
    from caused
    window queue_run as (partition by unit_id, life, run order by queue_order)
    qualify
        if(
            empty,
            by_player
            or coalesce(
                bool_or(by_player) over (
                    queue_run rows between unbounded preceding and 1 preceding
                ),
                true
            ),
            bool_or(by_player) over (
                queue_run rows between unbounded preceding and current row
            )
        )
),

owned as (
    -- the stretches a builder belongs to one team within a life: from it is finished, or
    -- given once finished, to the next gift or its death
    select
        unit_id,
        life,
        team,
        unit_def,
        kind,
        frame as from_frame,
        coalesce(
            lead(frame) over (partition by unit_id, life order by frame, event_order),
            getvariable('last_frame')
        ) as until_frame
    from (
        select
            *,
            bool_or(kind = 'finished') over (
                partition by unit_id, life order by frame, event_order
            ) as finished
        from event_lives
        where kind in ('finished', 'given', 'destroyed')
    )
    where finished or kind = 'destroyed'
),

stretches as (
    select owned.*, builders.kind as builder_kind, builders.build_power
    from owned
    join idle_builder_kinds as builders on builders.unit_def = owned.unit_def
    where owned.kind in ('finished', 'given') and owned.from_frame < owned.until_frame
),

changes as (
    select unit_id, life, frame, 0 as rank, 0 as change_order, true as idle
    from event_lives
    where kind = 'idle'
    union all
    select unit_id, life, frame, 1 as rank, queue_order as change_order, empty as idle
    from counted_queues
),

left_by_giver as (
    -- whether a given builder stood idle just before the gift, from its last change in
    -- the same life
    select stretch.unit_id, stretch.from_frame, change.idle
    from stretches as stretch
    join changes as change
        on change.unit_id = stretch.unit_id
        and change.life = stretch.life
        and change.frame < stretch.from_frame
    where stretch.kind = 'given'
    qualify row_number() over (
        partition by stretch.unit_id, stretch.from_frame
        order by change.frame desc, change.rank desc, change.change_order desc
    ) = 1
),

states as (
    -- the state after each frame with a change, within a stretch, starting as the
    -- builder came: busy when finished, as the giver left it when given
    select
        stretch.unit_id,
        stretch.team,
        stretch.unit_def,
        stretch.builder_kind,
        stretch.build_power,
        stretch.from_frame as stretch_from,
        stretch.until_frame as stretch_until,
        stretch.from_frame as frame,
        -1 as rank,
        -1 as change_order,
        coalesce(given.idle, false) as idle
    from stretches as stretch
    left join left_by_giver as given
        on given.unit_id = stretch.unit_id and given.from_frame = stretch.from_frame
    union all
    select
        stretch.unit_id,
        stretch.team,
        stretch.unit_def,
        stretch.builder_kind,
        stretch.build_power,
        stretch.from_frame,
        stretch.until_frame,
        change.frame,
        change.rank,
        change.change_order,
        change.idle
    from stretches as stretch
    join changes as change
        on change.unit_id = stretch.unit_id
        and change.life = stretch.life
        and change.frame >= stretch.from_frame
        and change.frame < stretch.until_frame
),

last_of_frame as (
    select *
    from states
    qualify row_number() over (
        partition by unit_id, stretch_from, frame
        order by rank desc, change_order desc
    ) = 1
),

runs as (
    select
        *,
        coalesce(
            lead(frame) over (partition by unit_id, stretch_from order by frame),
            stretch_until
        ) as next_frame,
        -- a change that ends an idle run within the stretch is a command filling the
        -- queue; at the stretch's end the builder died, was given or the state ended
        lead(frame) over (partition by unit_id, stretch_from order by frame) is not null
        as ended_by_order
    from last_of_frame
)

select
    unit_id,
    team,
    unit_def,
    builder_kind,
    build_power,
    frame as from_frame,
    next_frame as until_frame,
    ended_by_order
from runs
where idle and frame < next_frame;

-- Joined runs: two idle stretches of a builder that meet within one team are one.
create or replace temp table idle_builders as
with marked as (
    select
        *,
        coalesce(
            from_frame <> lag(until_frame) over unit_order
            or team <> lag(team) over unit_order,
            true
        ) as begins
    from idle_builder_stretches
    window unit_order as (partition by unit_id order by from_frame)
),

numbered as (
    select *, sum(begins::integer) over (partition by unit_id order by from_frame) as run
    from marked
)

select
    unit_id,
    team,
    any_value(unit_def) as unit_def,
    any_value(builder_kind) as builder_kind,
    any_value(build_power) as build_power,
    min(from_frame) as from_frame,
    max(until_frame) as until_frame,
    arg_max(ended_by_order, until_frame) as ended_by_order
from numbered
group by unit_id, run, team;
