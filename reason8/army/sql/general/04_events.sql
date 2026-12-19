-- What happened that a player's team could know, one row per player, frame, kind and
-- place. A team's events are its players' events too where `team_wide`.
--
-- `ping`: a teammate's ping (`pings`, joined as in `reason8.analysis.pings`), `help`
-- when its label asks for help. `threat`: a threat of the player opens (the army
-- table's threats, at their first event), `ally_threat` one of an ally, `big` either
-- one with at least `big_metal` of enemy army seen (`threat_sizes`). `loss`: the
-- player loses an extractor or a builder. `sighting`: the team first sees enemy army
-- (no scouts) in a cell. `arrival`: the player's army arrives in a cell
-- (`03_snapshots.sql`).
set variable step_frames = coalesce(getvariable('step_frames'), 0);

-- How much enemy army the team had in sight around each threat, as the player measures
-- it live when the threat opens: every enemy army unit the team has in sight then,
-- finished or not, within `threat_reach` of the threat's place (its first event's), so
-- that the samples and the player count the same units at the same moment from the
-- same point. With steps the threat opens at the first step at or after its first
-- event, with ticks at its first event. The army table's own measure (`threats`'
-- `enemy_metal`) also counts what the team learned of later, which the player could
-- not know when it decided. The player learns that a threat is big when it opens.
create or replace temp table threat_sizes as
with opened as (
    select row_number() over () as threat, threat.team, team.ally_team, threat.x, threat.z,
        if(
            getvariable('step_frames') > 0,
            ceil(threat.frame / getvariable('step_frames')) * getvariable('step_frames'),
            threat.frame
        )::integer as step_frame
    from threats as threat
    join teams as team using (team)
),
seen as (
    select opened.threat, life.metal,
        placed_coordinate(position.frame, position.x, life.from_frame, life.created_x)
            - opened.x as dx,
        placed_coordinate(position.frame, position.z, life.from_frame, life.created_z)
            - opened.z as dz
    from opened
    join sight_lines as sighting
        on sighting.ally_team = opened.ally_team and sighting.in_sight
        and sighting.from_frame <= opened.step_frame and opened.step_frame < sighting.until_frame
    join general_lives as life
        on life.unit_id = sighting.unit_id and life.is_army
        and life.from_frame <= opened.step_frame and opened.step_frame < life.until_frame
        and life.ally_team <> opened.ally_team and life.ally_team >= 0
    asof left join enemy_positions as position
        on position.unit_id = life.unit_id and position.from_frame = life.from_frame
        and position.ally_team = opened.ally_team and position.in_sight
        and position.frame <= opened.step_frame
),
sizes as (
    select threat, sum(metal) as enemy_metal
    from seen
    where dx * dx + dz * dz <= getvariable('threat_reach') * getvariable('threat_reach')
    group by threat
)

select opened.team, opened.step_frame as frame, opened.x, opened.z,
    coalesce(sizes.enemy_metal, 0) as enemy_metal
from opened
left join sizes using (threat);

create or replace temp table team_events as
select ping.team as source_team, ping.frame, if(ping.help, 'help', 'ping') as kind, ping.x, ping.z
from pings as ping
union all
select team, frame, 'threat', x, z from threats
union all
select team, frame, 'big', x, z from threat_sizes where enemy_metal >= getvariable('big_metal')
union all
select hurt.team, hurt.frame, 'loss', hurt.x, hurt.z
from hurt
join general_lives as life
    on life.unit_id = hurt.unit_id and life.team = hurt.team
    and life.from_frame <= hurt.frame and hurt.frame <= life.until_frame
where hurt.how = 'lost' and (life.extractor or life.class = 'builder')
union all
select team, frame, 'arrival', x, z from arrivals;

create or replace temp table first_sightings as
with seen as (
    select
        sighting.ally_team,
        greatest(sighting.from_frame, life.available_frame) as frame,
        cell_of(
            placed_coordinate(position.frame, position.x, life.from_frame, life.created_x),
            placed_coordinate(position.frame, position.z, life.from_frame, life.created_z)
        ) as cell
    from sight_lines as sighting
    join general_lives as life
        on life.unit_id = sighting.unit_id
        and life.available_frame < sighting.until_frame
        and life.until_frame > sighting.from_frame
        and life.ally_team <> sighting.ally_team and life.ally_team >= 0
    asof left join enemy_positions as position
        on position.unit_id = life.unit_id and position.from_frame = life.from_frame
        and position.ally_team = sighting.ally_team
        and position.in_sight
        and position.frame <= greatest(sighting.from_frame, life.available_frame)
    where sighting.in_sight and life.is_army
)

select
    ally_team,
    min(frame) as frame,
    (cell.cx + 0.5) * getvariable('cell') as x,
    (cell.cz + 0.5) * getvariable('cell') as z
from seen
group by ally_team, cell;

-- The events each player knows of: their own, those of the player's teammates that the
-- whole team hears of (pings, allies' threats) and the team's sightings.
create or replace temp table events as
with players as (select team, ally_team from teams)
select player.team, event.frame, event.kind, event.x::float as x, event.z::float as z
from team_events as event
join players as player on player.team = event.source_team
where event.kind in ('threat', 'big', 'loss', 'arrival')
union all
select player.team, event.frame,
    case when event.kind = 'threat' then 'ally_threat' else event.kind end,
    event.x, event.z
from team_events as event
join players as source on source.team = event.source_team
join players as player on player.ally_team = source.ally_team and player.team <> source.team
where event.kind in ('ping', 'help', 'threat', 'big')
union all
select player.team, sighting.frame, 'sighting', sighting.x, sighting.z
from first_sightings as sighting
join players as player using (ally_team);
