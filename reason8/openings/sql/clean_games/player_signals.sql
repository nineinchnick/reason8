-- One row per player of the games in `games`, with what can make the game unclean,
-- from the parsed-replay tables alone (before re-simulation). Reads the views
-- `games` (replay, end_frame), `players`, `events`, `commands` and the table
-- `player_widgets` (replay, team_id, automation_widgets), and the variables set by
-- `reason8.openings.clean`.
create or replace temp table player_signals as
with players_of_games as (
    select
        replay,
        player_id,
        team_id,
        ally_team_id,
        try_cast(trim(skill, '[]~() ') as double) as skill
    from players
    where role = 'player' and replay in (select replay from games)
), player_events as (
    select
        replay,
        player as player_id,
        min(frame) filter (where action = 'resign') as resign_frame,
        min(frame) filter (where type = 'playerleft') as first_left_frame,
        max(frame) filter (where type = 'playerleft') as last_left_frame,
        max(frame) filter (where action = 'join_team' and frame > 0) as rejoin_frame
    from events
    group by all
), command_minutes as (
    select replay, player as player_id, floor(frame / getvariable('frames_per_minute'))::int as minute
    from commands
    where frame >= 0
    group by all
), last_commands as (
    select replay, player_id, max(minute) as last_command_minute
    from command_minutes
    group by all
), stops as (
    -- A stop is the first resign, or the last leave after which the player gives no
    -- more commands (to the minute): a leave followed by a reconnect and commands is
    -- not one.
    select
        player.*,
        game.end_frame,
        player_event.resign_frame,
        player_event.first_left_frame,
        player_event.rejoin_frame,
        least(
            player_event.resign_frame,
            if(
                last_command.last_command_minute is null
                    or last_command.last_command_minute * getvariable('frames_per_minute')
                        <= player_event.last_left_frame,
                player_event.last_left_frame,
                null
            )
        ) as stop_frame
    from players_of_games as player
    join games as game using (replay)
    left join player_events as player_event using (replay, player_id)
    left join last_commands as last_command using (replay, player_id)
), idle_minutes as (
    -- Minutes of the window without a command while the player has neither resigned
    -- nor left; `run` numbers each run of consecutive such minutes.
    select
        stop.replay,
        stop.player_id,
        game_minute.minute,
        game_minute.minute - row_number() over (
            partition by stop.replay, stop.player_id order by game_minute.minute
        ) as run
    from stops as stop
    cross join lateral (
        select unnest(range(0, least(stop.end_frame // getvariable('frames_per_minute'), getvariable('window_minutes'))::int)) as minute
    ) as game_minute
    anti join command_minutes as command
        on command.replay = stop.replay
        and command.player_id = stop.player_id
        and command.minute = game_minute.minute
    where not coalesce(stop.resign_frame < game_minute.minute * getvariable('frames_per_minute'), false)
        and not coalesce(
            stop.first_left_frame < game_minute.minute * getvariable('frames_per_minute')
                and (stop.rejoin_frame is null or stop.rejoin_frame < stop.first_left_frame),
            false
        )
), idle_runs as (
    select replay, player_id, run, min(minute) as start_minute, count(*) as minutes
    from idle_minutes
    group by all
), longest_idle as (
    select replay, player_id, max(minutes) as longest_idle_minutes, arg_max(start_minute, minutes) as idle_start_minute
    from idle_runs
    group by all
), widget_frames as (
    -- The distinct frames with an order a widget sent (not a click), in the window
    -- after the orders queued before the game.
    select distinct replay, player as player_id, frame
    from commands
    where via <> 'COMMAND'
        and frame between getvariable('first_widget_frame') and getvariable('window_frames') - 1
), widget_gaps as (
    select replay, player_id, frame - lag(frame) over (partition by replay, player_id order by frame) as gap
    from widget_frames
), gap_counts as (
    select replay, player_id, gap, count(*) as gaps
    from widget_gaps
    where gap >= getvariable('shortest_widget_gap')
    group by all
), widget_rhythm as (
    -- The most common gap between widget orders and its share of all gaps; ties go to
    -- the shorter gap.
    select
        replay,
        player_id,
        sum(gaps) over (partition by replay, player_id) as total_gaps,
        gaps / sum(gaps) over (partition by replay, player_id) as top_share,
        gap as top_gap
    from gap_counts
    qualify row_number() over (partition by replay, player_id order by gaps desc, gap) = 1
)
select
    stop.replay,
    stop.player_id,
    stop.team_id,
    stop.ally_team_id,
    stop.skill,
    stop.end_frame,
    stop.stop_frame,
    coalesce(
        stop.stop_frame < stop.end_frame - getvariable('stop_game_goes_on_frames')
            and stop.stop_frame < getvariable('window_frames'),
        false
    ) as stopped_early,
    coalesce(idle.longest_idle_minutes, 0) as longest_idle_minutes,
    idle.idle_start_minute,
    coalesce(idle.longest_idle_minutes, 0) >= getvariable('idle_minutes') as idle_long,
    coalesce(
        rhythm.total_gaps >= getvariable('periodic_gaps')
            and rhythm.top_share >= getvariable('periodic_share')
            and rhythm.top_gap >= getvariable('periodic_gap'),
        false
    ) as periodic_widget_orders,
    coalesce(
        len(list_filter(widget.automation_widgets, lambda name: not list_contains(getvariable('widgets_not_deciding_builds'), name))) > 0,
        false
    ) as build_deciding_widget,
    coalesce(
        stop.skill - avg(stop.skill) over (partition by stop.replay) < -getvariable('below_lobby_points'),
        false
    ) as far_below_lobby
from stops as stop
left join longest_idle as idle using (replay, player_id)
left join widget_rhythm as rhythm using (replay, player_id)
left join player_widgets as widget using (replay, team_id);
