-- The study's tables over `hit_seconds` (`03_moments.sql`). Each statement starts with
-- a `-- name:` line; `{by}` is the column a table is split by and `{moments}` the
-- condition that picks its moments, both filled in by `tools/learned_retreat_report.py`.

-- name: leave_rates
select {by} as split,
    count(*) as moments,
    count(distinct game) as games,
    round(100 * avg(order_3s::integer), 1) as order_3s,
    round(100 * avg(order_5s::integer), 1) as order_5s,
    round(100 * avg(order_10s::integer), 1) as order_10s,
    round(100 * avg(order_20s::integer), 1) as order_20s,
    round(100 * avg(position_3s::integer), 1) as position_3s,
    round(100 * avg(position_5s::integer), 1) as position_5s,
    round(100 * avg(position_10s::integer), 1) as position_10s,
    round(100 * avg(position_20s::integer), 1) as position_20s,
    round(100 * avg(any_order_5s::integer), 1) as any_order_5s,
    round(100 * avg(under_threshold::integer), 1) as rule_would
from hit_seconds
where {moments} and not died_2s
group by all
order by all;

-- name: outcomes
-- Left (by position within 10 s) against stayed, split by the local balance the team
-- could see. Stayed units are split by whether the player gave them any other new order
-- within 10 s: those had the player's attention as leaving ones did.
with marked as (
    select *,
        case
            when position_10s then '1 left'
            when order_10s then '2 ordered back, not clear'
            when coalesce(first_order_after <= 300, false) then '3 stayed, other order'
            else '4 stayed, no order'
        end as choice
    from hit_seconds
    where {moments} and not died_2s
)

select {by} as split, choice,
    count(*) as moments,
    round(100 * avg(died_30s::integer), 1) as died_30s,
    round(100 * avg(died_60s::integer), 1) as died_60s,
    round(avg(died_60s::integer * metal)) as own_metal_lost_60s,
    round(avg(dealt_next_60s)) as dealt_60s,
    round(100 * avg((fought_again_after_30s and not died_60s)::integer), 1) as came_back,
    round(avg(side_lost_60s)) as side_lost_60s,
    round(avg(enemy_lost_60s)) as enemy_lost_60s,
    round(sum(enemy_lost_60s) / nullif(sum(side_lost_60s), 0), 2) as local_trade_60s,
    round(avg(true_enemy_army_metal / with_unit_metal), 2) as true_enemy_per_own
from marked
where choice is not null
group by all
order by all;

-- name: per_game
-- How often the rule's trigger is met in a game, against how often players pulled a unit
-- back, per player and game: fights entered, threshold crossings (the rule's retreats)
-- and units moved back within 10 s of a crossing.
with per_player as (
    select game, team,
        count(*) filter (where starts_episode and not died_2s) as fights,
        count(*) filter (where crosses_threshold and not died_2s) as crossings,
        count(*) filter (where crosses_threshold) as crossings_with_dying,
        count(*) filter (where crosses_threshold and not died_2s and position_10s)
            as crossings_left_10s,
        count(*) filter (where crosses_threshold and not died_2s and order_10s)
            as crossings_ordered_10s
    from hit_seconds
    where {moments}
    group by all
)

select split, count(*) as player_games,
    round(avg(fights), 1) as fights,
    round(avg(crossings_with_dying), 1) as rule_crossings,
    round(avg(crossings), 1) as crossings_alive_2s,
    round(avg(crossings_left_10s), 1) as left_10s,
    round(avg(crossings_ordered_10s), 1) as ordered_10s
from per_player
join (select distinct game, team, {by} as split from hit_seconds) using (game, team)
group by all
order by all;

-- name: retreat_deaths
-- In an arm where the rule sends each unit back when it crosses its threshold: which of
-- those units died within 60 s, by how far they were from their start and how the local
-- balance looked to their team and in full.
select {by} as split,
    count(*) as retreats,
    round(100 * avg(died_30s::integer), 1) as died_30s,
    round(100 * avg(died_60s::integer), 1) as died_60s,
    round(median(home_distance)) as home_distance,
    round(median(home_distance / speed)) as seconds_home,
    round(100 * avg((true_enemy_army_metal + enemy_defence_metal > with_unit_metal)::integer), 1)
        as outweighed,
    round(median(health_pct)) as health_pct,
    round(median(frames_into_episode / 30)) as seconds_into_fight
from hit_seconds
where {moments}
group by all
order by all;

-- name: crossing_net
-- A unit's net metal over the 30 s after it crosses its threshold, per metal it costs:
-- the metal it destroyed, less its own if it died. In arm 0 nothing pulls it back, in
-- the retreat arm the rule does: the two arms' difference at these moments is what
-- leaving gained the bot in its own fights, with no player choosing which units left.
select {by} as split,
    count(*) as crossings,
    round(100 * avg(died_30s::integer), 1) as died_30s,
    round(avg(dealt_next_30s / metal), 3) as dealt_per_metal,
    round(avg(least(greatest((dealt_next_30s - metal * died_30s::integer) / metal, -1), 3)), 3)
        as net_per_metal,
    round(100 * avg(position_10s::integer), 1) as moved_back_10s
from hit_seconds
where {moments} and not died_2s
group by all
order by all;

-- name: order_direction
-- Where the first new order within 5 s sends a hit unit: back (300 elmos closer to its
-- start and further from its attacker), at the enemy (300 closer to its attacker), or
-- elsewhere; orders without a place (stop, a unit target) apart.
select {by} as split,
    count(*) as ordered,
    round(100 * avg((first_order_home is null)::integer), 1) as no_place,
    round(100 * avg((first_order_home >= 300 and first_order_away >= 300)::integer), 1)
        as back,
    round(100 * avg((first_order_away <= -300)::integer), 1) as at_enemy,
    round(100 * avg((first_order_command = 10)::integer), 1) as move,
    round(100 * avg((first_order_command = 16)::integer), 1) as fight,
    round(100 * avg((first_order_command = 20)::integer), 1) as attack
from hit_seconds
where {moments} and not died_2s and first_order_after <= 150
group by all
order by all;
