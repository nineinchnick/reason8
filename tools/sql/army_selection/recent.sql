-- Reconstruct each previous click or formation, including held updates.
-- Never use the current gesture or a property of the step that contains it.
with actions as (
    select
        player_slot, frame, gesture_seq,
        command = 'MOVE' as movement,
        origin = 'formation' as formation,
        shift as queued,
        list_sort(list_distinct(flatten(list(unit_ids)))) as recipients,
        avg(params[1]) filter (command = 'MOVE') as x,
        avg(params[3]) filter (command = 'MOVE') as z
    from packets
    where frame > 0
    group by all
), histories as (
    select player_slot, frame,
        list({
            'frame': frame, 'movement': movement, 'formation': formation,
            'queued': queued, 'recipients': recipients, 'x': x, 'z': z
        }) over (
            partition by player_slot order by frame, gesture_seq
            rows between 5 preceding and current row
        ) as recent
    from actions
    qualify row_number() over (
        partition by player_slot, frame order by gesture_seq desc
    ) = 1
), instances as (
    select
        decisions.player_slot, decisions.step_index, decisions.frame, recent
    from decisions
    asof left join histories
        on decisions.player_slot = histories.player_slot and decisions.frame > histories.frame
), pairs as (
    select
        player_slot, step_index, frame, depth,
        recent[-depth] as action, recent[-depth - 1] as prior, recent[-1] as latest
    from instances cross join range(1, 7) as slots(depth)
)
select
    player_slot, step_index,
    list(frame - action.frame order by depth) as elapsed,
    list(action.movement order by depth) as movement,
    list(action.formation order by depth) as was_formation,
    list(action.queued order by depth) as queued,
    list(len(action.recipients) order by depth) as size,
    list(action.frame - prior.frame order by depth) as spacing,
    list(action.recipients = prior.recipients order by depth) as same,
    list(list_has_any(action.recipients, prior.recipients) order by depth) as shared,
    list(list_has_any(action.recipients, latest.recipients) order by depth) as with_latest,
    list(sqrt((action.x - prior.x)^2 + (action.z - prior.z)^2) order by depth) as point_distance
from pairs
group by player_slot, step_index
order by player_slot, step_index;
