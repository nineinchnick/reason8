-- A batch of games' state exports, read straight from their files: every finished
-- mobile unit each second, the structures that stand, the deaths, the enemy damage
-- each unit took per second, the selected queues and what each ally team saw.
-- The full state is read, what no team saw too; `02_seconds.sql` says which columns a
-- team could know.
--
-- Variables: the lists `units_files`, `positions_files`, `unit_damage_files`,
-- `events_files`, `order_files`, `visibility_files` and the `queue_suffix`
-- appended to each game prefix (`queues.parquet` for workers, `army_queues.parquet`
-- for the army). Tables: `batch_games` (prefix, game), `batch_teams` (game, team,
-- ally_team) and `kinds`.

create or replace temp table lifecycle as
select game.game, event.unit_id, event.unit_def, event.team, event.frame,
    event.x, event.z, event.kind, event.file_row_number
from read_parquet(getvariable('events_files'), union_by_name = true,
    filename = true, file_row_number = true) as event
join batch_games as game on event.filename = game.prefix || 'events.parquet'
where event.kind in ('created', 'finished', 'destroyed', 'given');

-- As in shared/lives.sql, ownership intervals are half-open. A transfer
-- preserves completion, but starts a fresh history for the new owner.
create or replace temp table lives as
with changes as (
    select event.* exclude (file_row_number),
        last_value(if(event.kind = 'given', null, event.kind) ignore nulls) over history as state,
        lead(event.frame, 1, 2147483647) over history as until_frame,
        lead(event.kind) over history as ending
    from lifecycle as event
    window history as (partition by event.game, event.unit_id order by event.frame, event.file_row_number)
)
select game, unit_id, unit_def, team, frame as from_frame, until_frame,
    ending = 'destroyed' as died, x, z
from changes
where state = 'finished' and frame < until_frame;

create or replace temp table snapshots as
select game.game, unit.frame, unit.unit_id, unit.unit_def, unit.team, unit.x, unit.z,
    unit.health_pct
from read_parquet(getvariable('units_files'), filename = true) as unit
join batch_games as game on unit.filename = game.prefix || 'units.parquet'
where unit.build_pct >= 100;

create or replace temp table track as
with every_second as (
    select game.game, position.frame, position.unit_id, position.x, position.z,
        position.health_pct
    from read_parquet(getvariable('positions_files'), filename = true) as position
    join batch_games as game on position.filename = game.prefix || 'positions.parquet'
    union all
    select game, frame, unit_id, x, z, health_pct from snapshots
)
select second.*, life.unit_def, life.team, life.from_frame, life.until_frame, life.died,
    team.ally_team, kind.class, kind.target_class, kind.metal, kind.health as max_health, kind.speed, kind.range,
    kind.class in ('raider', 'assault', 'artillery', 'antiair', 'support', 'air', 'naval')
        as is_army
from every_second as second
join lives as life using (game, unit_id)
join batch_teams as team using (game, team)
join kinds as kind using (unit_def)
where second.frame >= life.from_frame and second.frame < life.until_frame;

-- The defences that stand, and what an enemy takes each for. The engine shows an enemy some
-- types as another (`shown_as`): a pop-up tower as a piece of wall, which is no defence.
create or replace temp table structures as
select life.game, life.unit_id, life.team, team.ally_team, life.x::double as x,
    life.z::double as z, shown.class = 'defence' as shown_as_defence,
    shown.metal as shown_metal, life.from_frame, life.until_frame
from lives as life
join batch_teams as team using (game, team)
join kinds as kind using (unit_def)
join kinds as shown on shown.unit_def = coalesce(kind.shown_as, kind.unit_def)
where kind.class = 'defence' or shown.class = 'defence';

-- Each team's start: where its commander first stood.
create or replace temp table starts as
select game, team, arg_min(x, frame)::double as x, arg_min(z, frame)::double as z
from snapshots
join kinds using (unit_def)
where class = 'commander'
group by game, team;

-- Damage from enemies per damaged unit and second (frames are whole seconds), with the
-- attacker that did most of it. Count unknown hits like the live controller's
-- unseen weapon hits. The export separates paralysis but lacks the weapon id
-- that lets the controller rule out terrain damage.
create or replace temp table enemy_damage as
select game.game, damage.frame, damage.unit_id, life.from_frame,
    sum(damage.damage) as damage,
    arg_max(damage.attacker, damage.damage order by damage.attacker) as attacker
from read_parquet(getvariable('unit_damage_files'), filename = true) as damage
join batch_games as game on damage.filename = game.prefix || 'unit_damage.parquet'
join lives as life on life.game = game.game and life.unit_id = damage.unit_id
    and life.team = damage.team and life.unit_def = damage.unit_def
    and damage.frame >= life.from_frame and damage.frame < life.until_frame
join batch_teams as hurt_team on hurt_team.game = game.game and hurt_team.team = damage.team
left join batch_teams as attacking_team
    on attacking_team.game = game.game and attacking_team.team = damage.attacker_team
where damage.damage > 0
    and (damage.attacker_team = -1 or hurt_team.ally_team <> attacking_team.ally_team)
group by all;

-- New orders to selected units: a whole new queue (`set`), or orders added at the end of
-- one (`drop` with orders). The engine's own progress (`head`, plain `drop`) is not an
-- order. The first new order's place, where it has one.
create or replace temp table new_orders as
select game.game, queue.frame, queue.unit_id, queue.team, queue.change,
    queue.orders[1].command as command,
    if(len(queue.orders[1].params) >= 3, queue.orders[1].params[1], null)::double as x,
    if(len(queue.orders[1].params) >= 3, queue.orders[1].params[3], null)::double as z
from read_parquet(getvariable('order_files'), filename = true) as queue
join batch_games as game on queue.filename = game.prefix || getvariable('queue_suffix')
where queue.change = 'set' or (queue.change = 'drop' and len(queue.orders) > 0);

-- Stretches in which an ally team had an enemy unit in sight (`los`).
create or replace temp table seen as
with changes as (
    select game.game, sight.unit_id, sight.ally_team, sight.sense, sight.frame,
        sight.entered,
        lead(sight.frame) over (
            partition by game.game, sight.unit_id, sight.ally_team, sight.sense
            order by sight.frame, sight.file_row_number
        ) as next_frame
    from read_parquet(getvariable('visibility_files'), filename = true, file_row_number = true) as sight
    join batch_games as game on sight.filename = game.prefix || 'visibility.parquet'
    where sight.sense = 'los'
),
endings as (
    select event.game, event.unit_id, observer.ally_team, event.frame
    from lifecycle as event
    join (select distinct game, ally_team from batch_teams) as observer using (game)
    where event.kind = 'destroyed'
    union all
    select event.game, event.unit_id, receiver.ally_team, event.frame
    from lifecycle as event
    join batch_teams as receiver using (game, team)
    where event.kind = 'given'
)

-- The exporter forgets a destroyed unit for every observer, and a transferred
-- unit only for its receiving ally team. A sighting can start during
-- construction, before the finished unit appears in lives.
select sight.game, sight.unit_id, sight.ally_team, sight.sense, sight.frame as from_frame,
    least(sight.next_frame, ending.frame, 2147483647) as until_frame
from changes as sight
asof left join endings as ending
    on sight.game = ending.game and sight.unit_id = ending.unit_id
    and sight.ally_team = ending.ally_team and sight.frame <= ending.frame
where sight.entered;
