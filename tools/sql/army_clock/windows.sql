-- A step starts once. Later updates of a held gesture remain observations.
create or replace temp table clicks as
with gestures as (
    select player_slot, step_index, frame, gesture_seq,
        first(command) as command, first(origin) as origin, first(shift) as shifted,
        list_sort(list_distinct(flatten(list(unit_ids)))) as ids,
        avg(params[1]) filter (command = 'MOVE') as x,
        avg(params[3]) filter (command = 'MOVE') as z
    from packets
    where frame > 0 and frame < getvariable('end_frame')
    group by player_slot, step_index, frame, gesture_seq
)
select *,
    frame - frame % getvariable('width') as start,
    row_number() over (partition by player_slot, step_index order by gesture_seq) = 1 as fresh
from gestures;

-- Preserve updates that occur between the last decision and the window edge.
create or replace temp table history as
with ordered as (
    select *,
        lag(ids) over earlier as previous,
        lag(frame) over earlier as prior_frame,
        lag(x) over earlier as prior_x, lag(z) over earlier as prior_z
    from clicks
    window earlier as (partition by player_slot order by frame, gesture_seq)
)
select player_slot, start,
    count(*) as updates, countif(fresh) as orders,
    last(frame order by gesture_seq) as recent,
    last(command order by gesture_seq) as kind,
    last(origin = 'formation' order by gesture_seq) as formation,
    last(shifted order by gesture_seq) as queued,
    last(len(ids) order by gesture_seq) as size,
    last(ids = previous order by gesture_seq) as same,
    last(list_has_any(ids, previous) order by gesture_seq) as shared,
    last(frame - prior_frame order by gesture_seq) as spacing,
    last(x - prior_x order by gesture_seq) as dx,
    last(z - prior_z order by gesture_seq) as dz
from ordered
group by player_slot, start;

with goals as (
    select * from clicks where fresh
    qualify row_number() over (partition by player_slot, start order by gesture_seq) = 1
), moves as (
    select * from clicks where command = 'MOVE'
    qualify row_number() over (partition by player_slot, start order by gesture_seq desc) = 1
), ticks as (
    select team as player_slot, i::integer as start
    from slots cross join range(0, getvariable('end_frame'), getvariable('width')) as series(i)
)
select ticks.player_slot, ticks.start,
    goals.step_index,
    case when goals.command is null then 0
         when goals.command <> 'MOVE' then 1
         when moves.ids is not null and not list_has_any(moves.ids,goals.ids) then 3
         else 2 end as label,
    goals.frame as action_frame,
    goals.ids = moves.ids as repeated,
    moves.frame as last_move_frame, len(moves.ids) as last_size,
    earlier.recent as last_frame,
    earlier.kind = 'MOVE' as moved,
    earlier.kind = 'FIGHT' as fought,
    earlier.kind = 'ATTACK' as attacked,
    earlier.* exclude(player_slot, start, kind, recent)
from ticks
asof left join history as earlier
    on ticks.player_slot = earlier.player_slot and ticks.start > earlier.start
asof left join moves
    on ticks.player_slot = moves.player_slot and ticks.start > moves.start
left join goals on ticks.player_slot = goals.player_slot and ticks.start = goals.start
order by ticks.player_slot, ticks.start;
