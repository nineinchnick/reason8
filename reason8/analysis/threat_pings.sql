create or replace temp view ping_threats as
select threat.*, game.replay, player.ally_team_id
from (
    select *, row_number() over () as ordinality
    from read_parquet(getvariable('threat_files'))
    where frame >= 0 and frame < getvariable('report_frames')
) as threat
join ping_games as game using (match_id)
join ping_players as player on player.replay = game.replay and player.slot = threat.player_slot;

-- Shift the pings back to compare the same place and time window five minutes later.
with windows as (
    select replay, ally_team_id, frame - shift as frame, x, z, shift > 0 as control
    from player_pings
    cross join unnest([0, getvariable('control_frames')]) as offsets(shift)
),
nearby as (
    select threat.match_id, threat.player_slot, threat.threat_index,
        bool_or(not ping.control) as pinged, bool_or(ping.control) as control
    from ping_threats as threat
    join windows as ping
        on ping.replay = threat.replay and ping.ally_team_id = threat.ally_team_id
        and ping.frame between threat.frame - getvariable('before_frames')
            and threat.last_frame + getvariable('after_frames')
    where list_bool_or(list_transform(list_zip(threat.event_x, threat.event_z),
        lambda event: (event[1]::double - ping.x) ^ 2 + (event[2]::double - ping.z) ^ 2
            <= getvariable('near_squared')))
    group by all
)
select threat.* exclude (ordinality), coalesce(nearby.pinged, false) as pinged,
    case when threat.last_frame + getvariable('after_frames') + getvariable('control_frames')
        < getvariable('report_frames') then coalesce(nearby.control, false) end as control
from ping_threats as threat
left join nearby using (match_id, player_slot, threat_index)
-- Keep the split and file order that the greedy fight merge receives for same-frame threats.
order by threat.ordinality;
