-- A batch of games' state exports, read straight from their files: every finished
-- mobile unit each second, the structures that stand, the deaths, the enemy damage
-- each unit took per second, the queues of army units and what each ally team saw.
-- The full state is read, what no team saw too; `02_seconds.sql` says which columns a
-- team could know.
--
-- Variables: the lists `units_files`, `positions_files`, `unit_damage_files`,
-- `events_files`, `army_queues_files`, `visibility_files`; the tables `batch_games`
-- (replay, game) and `batch_teams` (game, team, ally_team, skill, controlled) and
-- `kinds` (unit_def, class, metal, health, speed, range, retreat_health) made by the
-- caller.

create or replace temp table snapshots as
select game.game, unit.frame, unit.unit_id, unit.unit_def, unit.team, unit.x, unit.z,
    unit.health_pct
from read_parquet(getvariable('units_files')) as unit
join batch_games as game using (replay)
where unit.build_pct >= 100;

-- `positions` has every second but the snapshot seconds; its type and owner come from
-- the last snapshot, so a unit's first seconds before its first snapshot are left out.
create or replace temp table track as
with seconds as (
    select game.game, position.frame, position.unit_id, position.x, position.z,
        position.health_pct
    from read_parquet(getvariable('positions_files')) as position
    join batch_games as game using (replay)
),

owned as (
    select second.game, second.frame, second.unit_id, snapshot.unit_def, snapshot.team,
        second.x, second.z, second.health_pct
    from seconds as second
    asof join snapshots as snapshot
        on second.game = snapshot.game and second.unit_id = snapshot.unit_id
        and second.frame >= snapshot.frame
),

every_second as (
    select * from owned
    union all
    select * from snapshots
)

select second.*, team.ally_team, kind.class, kind.metal, kind.health as max_health,
    kind.speed, kind.range, kind.retreat_health,
    kind.class in ('raider', 'assault', 'artillery', 'antiair', 'support', 'air', 'naval')
        as is_army
from every_second as second
join batch_teams as team using (game, team)
join kinds as kind using (unit_def);

create or replace temp table life_events as
select game.game, event.frame, event.kind, event.unit_id, event.unit_def, event.team,
    event.x, event.z
from read_parquet(getvariable('events_files'), union_by_name = true) as event
join batch_games as game using (replay)
where event.kind in ('finished', 'destroyed', 'given');

-- Finished units' deaths, with their owner and place then.
create or replace temp table deaths as
select death.game, death.frame, death.unit_id, death.team, team.ally_team,
    death.x::double as x, death.z::double as z, kind.class, kind.metal,
    kind.class in ('raider', 'assault', 'artillery', 'antiair', 'support', 'air', 'naval')
        as is_army
from life_events as death
join batch_teams as team using (game, team)
join kinds as kind using (unit_def)
where death.kind = 'destroyed'
    and exists (
        select 1 from life_events as finish
        where finish.game = death.game and finish.unit_id = death.unit_id
            and finish.kind = 'finished' and finish.frame <= death.frame
    );

-- Defences and other armed structures while they stand (they do not move).
create or replace temp table structures as
select finish.game, finish.unit_id, finish.team, team.ally_team, finish.x::double as x,
    finish.z::double as z, kind.class, kind.metal, finish.frame as from_frame,
    coalesce(
        (
            select min(gone.frame) from life_events as gone
            where gone.game = finish.game and gone.unit_id = finish.unit_id
                and gone.kind in ('destroyed', 'given') and gone.frame > finish.frame
        ),
        2147483647
    ) as until_frame
from life_events as finish
join batch_teams as team using (game, team)
join kinds as kind using (unit_def)
where finish.kind = 'finished' and kind.class = 'defence';

-- Each team's start: where its commander first stood.
create or replace temp table starts as
select game, team, arg_min(x, frame)::double as x, arg_min(z, frame)::double as z
from snapshots
join kinds using (unit_def)
where class = 'commander'
group by game, team;

-- Damage from enemies per damaged unit and second (frames are whole seconds), with the
-- attacker that did most of it.
create or replace temp table enemy_damage as
select game.game, damage.frame, damage.unit_id,
    sum(damage.damage) as damage,
    arg_max(damage.attacker, damage.damage) as attacker,
    arg_max(damage.attacker_def, damage.damage) as attacker_def
from read_parquet(getvariable('unit_damage_files')) as damage
join batch_games as game using (replay)
join batch_teams as hurt_team on hurt_team.game = game.game and hurt_team.team = damage.team
join batch_teams as attacking_team
    on attacking_team.game = game.game and attacking_team.team = damage.attacker_team
where hurt_team.ally_team <> attacking_team.ally_team and damage.damage > 0
group by all;

-- Damage each unit dealt to enemies per second, in the victims' metal: damage over the
-- victim's full health times its metal, so killing a unit outright counts its metal.
create or replace temp table dealt as
select game.game, damage.frame, damage.attacker as unit_id,
    sum(least(damage.damage / nullif(kind.health, 0), 1) * kind.metal) as metal
from read_parquet(getvariable('unit_damage_files')) as damage
join batch_games as game using (replay)
join batch_teams as hurt_team on hurt_team.game = game.game and hurt_team.team = damage.team
join batch_teams as attacking_team
    on attacking_team.game = game.game and attacking_team.team = damage.attacker_team
join kinds as kind on kind.unit_def = damage.unit_def
where hurt_team.ally_team <> attacking_team.ally_team and damage.damage > 0
group by all;

-- New orders to army units: a whole new queue (`set`), or orders added at the end of
-- one (`drop` with orders). The engine's own progress (`head`, plain `drop`) is not an
-- order. The first new order's place, where it has one.
create or replace temp table new_orders as
select game.game, queue.frame, queue.unit_id, queue.change,
    queue.orders[1].command as command,
    if(len(queue.orders[1].params) >= 3, queue.orders[1].params[1], null)::double as x,
    if(len(queue.orders[1].params) >= 3, queue.orders[1].params[3], null)::double as z
from read_parquet(getvariable('army_queues_files')) as queue
join batch_games as game using (replay)
where queue.change = 'set' or (queue.change = 'drop' and len(queue.orders) > 0);

-- Stretches in which an ally team had an enemy unit in sight (`los`) or on radar.
create or replace temp table seen as
with changes as (
    select game.game, sight.unit_id, sight.ally_team, sight.sense, sight.frame,
        sight.entered,
        lead(sight.frame) over (
            partition by game.game, sight.unit_id, sight.ally_team, sight.sense
            order by sight.frame
        ) as next_frame
    from read_parquet(getvariable('visibility_files')) as sight
    join batch_games as game using (replay)
)

select game, unit_id, ally_team, sense, frame as from_frame,
    coalesce(next_frame, 2147483647) as until_frame
from changes
where entered;
