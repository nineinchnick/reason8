-- Every second in which an army unit took enemy damage, a moment a retreat could be
-- decided ("a hit second"), with what its team could know then and what happened
-- after. Columns named `true_*` and every follow-up column read the full state and are
-- for analysis and labels only, never inputs.
--
-- A fight of a unit ("an episode") starts at a hit second with no enemy damage to the
-- unit in the 20 s before; it is the same fight while the gaps stay shorter.
-- Variables: `radius` (elmos around the unit for the local balance), `episode_gap`,
-- `leave_away`, `leave_home`, `order_away`, `order_home` (elmos, see below).

create or replace temp table hits as
with army_hits as (
    select hurt.game, hurt.frame, hurt.unit_id, hurt.damage, hurt.attacker,
        hurt.attacker_def, unit.team, unit.ally_team, unit.unit_def, unit.class, unit.metal,
        unit.max_health, unit.speed, unit.range, unit.retreat_health, unit.x::double as x,
        unit.z::double as z, unit.health_pct
    from enemy_damage as hurt
    join track as unit using (game, frame, unit_id)
    where unit.is_army
),

gaps as (
    select *,
        frame - lag(frame) over (partition by game, unit_id order by frame) as gap
    from army_hits
),

episodes as (
    select *,
        coalesce(gap > getvariable('episode_gap'), true) as starts_episode,
        sum(coalesce(gap > getvariable('episode_gap'), true)::integer) over (
            partition by game, unit_id order by frame rows unbounded preceding
        ) as episode
    from gaps
),

under as (
    select *,
        retreat_health > 0 and health_pct <= retreat_health * 100 as under_threshold
    from episodes
)

select *,
    under_threshold and not coalesce(
        bool_or(under_threshold) over (
            partition by game, unit_id, episode order by frame
            rows between unbounded preceding and 1 preceding
        ),
        false
    ) as crosses_threshold,
    row_number() over (partition by game, unit_id, episode order by frame) - 1
        as seconds_into_episode_rank,
    frame - first_value(frame) over (partition by game, unit_id, episode order by frame)
        as frames_into_episode
from under;

-- Where the main attacker stood: a mobile unit's place that second, else a structure's.
create or replace temp table attacker_places as
select hit.game, hit.frame, hit.unit_id,
    coalesce(mobile.x::double, standing.x) as attacker_x,
    coalesce(mobile.z::double, standing.z) as attacker_z
from hits as hit
left join track as mobile
    on mobile.game = hit.game and mobile.frame = hit.frame and mobile.unit_id = hit.attacker
left join structures as standing
    on standing.game = hit.game and standing.unit_id = hit.attacker;

-- Army near each hit unit that second, own side and enemy, and of the enemy what the
-- unit's ally team had in sight or on radar.
create or replace temp table neighbours as
with pairs as (
    select hit.game, hit.frame, hit.unit_id, hit.team as hit_team,
        hit.ally_team as hit_ally, other.unit_id as other_id, other.team, other.ally_team,
        other.metal, other.class,
        sqrt((other.x - hit.x) ^ 2 + (other.z - hit.z) ^ 2) as distance
    from hits as hit
    join track as other on other.game = hit.game and other.frame = hit.frame
    where other.is_army and other.unit_id <> hit.unit_id
        and abs(other.x - hit.x) <= getvariable('radius')
        and abs(other.z - hit.z) <= getvariable('radius')
),

near as (
    select * from pairs where distance <= getvariable('radius')
),

marked as (
    select near.*,
        exists (
            select 1 from seen
            where seen.game = near.game and seen.unit_id = near.other_id
                and seen.ally_team = near.hit_ally and seen.sense = 'los'
                and near.frame >= seen.from_frame and near.frame < seen.until_frame
        ) as in_sight,
        exists (
            select 1 from seen
            where seen.game = near.game and seen.unit_id = near.other_id
                and seen.ally_team = near.hit_ally and seen.sense = 'radar'
                and near.frame >= seen.from_frame and near.frame < seen.until_frame
        ) as on_radar
    from near
)

select game, frame, unit_id,
    coalesce(sum(metal) filter (where ally_team = hit_ally), 0) as side_army_metal,
    coalesce(sum(metal) filter (where team = hit_team), 0) as own_army_metal,
    count(*) filter (where ally_team = hit_ally) as side_army_units,
    coalesce(sum(metal) filter (where ally_team <> hit_ally and in_sight), 0)
        as seen_enemy_army_metal,
    count(*) filter (where ally_team <> hit_ally and in_sight) as seen_enemy_army_units,
    count(*) filter (where ally_team <> hit_ally and on_radar and not in_sight)
        as radar_enemy_blips,
    coalesce(sum(metal) filter (where ally_team <> hit_ally), 0) as true_enemy_army_metal
from marked
group by game, frame, unit_id;

-- Enemy defences near each hit unit in the unit's ally team's sight that second.
create or replace temp table near_defences as
select hit.game, hit.frame, hit.unit_id, sum(defence.metal) as enemy_defence_metal
from hits as hit
join structures as defence
    on defence.game = hit.game and defence.ally_team <> hit.ally_team
    and hit.frame >= defence.from_frame and hit.frame < defence.until_frame
where abs(defence.x - hit.x) <= getvariable('radius')
    and abs(defence.z - hit.z) <= getvariable('radius')
    and sqrt((defence.x - hit.x) ^ 2 + (defence.z - hit.z) ^ 2) <= getvariable('radius')
    and exists (
        select 1 from seen
        where seen.game = hit.game and seen.unit_id = defence.unit_id
            and seen.ally_team = hit.ally_team and seen.sense = 'los'
            and hit.frame >= seen.from_frame and hit.frame < seen.until_frame
    )
group by all;

-- The enemy's starts, averaged: where the front points to.
create or replace temp table enemy_starts as
select own.game, own.team, avg(enemy.x) as x, avg(enemy.z) as z
from batch_teams as own
join batch_teams as other_team
    on other_team.game = own.game and other_team.ally_team <> own.ally_team
join starts as enemy on enemy.game = other_team.game and enemy.team = other_team.team
group by own.game, own.team;

create or replace temp table seconds as
with recent as (
    select hit.game, hit.frame, hit.unit_id,
        (
            select coalesce(sum(before.damage), 0) from enemy_damage as before
            where before.game = hit.game and before.unit_id = hit.unit_id
                and before.frame > hit.frame - 150 and before.frame <= hit.frame
        ) as damage_5s,
        (
            select coalesce(sum(given.metal), 0) from dealt as given
            where given.game = hit.game and given.unit_id = hit.unit_id
                and given.frame > hit.frame - 150 and given.frame <= hit.frame
        ) as dealt_5s,
        (
            select coalesce(sum(given.metal), 0) from dealt as given
            where given.game = hit.game and given.unit_id = hit.unit_id
                and given.frame > hit.frame and given.frame <= hit.frame + 900
        ) as dealt_next_30s,
        (
            select coalesce(sum(given.metal), 0) from dealt as given
            where given.game = hit.game and given.unit_id = hit.unit_id
                and given.frame > hit.frame and given.frame <= hit.frame + 1800
        ) as dealt_next_60s,
        (
            select min(death.frame) from deaths as death
            where death.game = hit.game and death.unit_id = hit.unit_id
                and death.frame >= hit.frame
        ) as death_frame,
        exists (
            select 1 from enemy_damage as later
            where later.game = hit.game and later.unit_id = hit.unit_id
                and later.frame >= hit.frame + 900
        ) or exists (
            select 1 from dealt as later
            where later.game = hit.game and later.unit_id = hit.unit_id
                and later.frame >= hit.frame + 900
        ) as fought_again_after_30s
    from hits as hit
),

later_places as (
    select hit.game, hit.frame, hit.unit_id,
        any_value(place.x) filter (where place.frame = hit.frame + 90) as x_3s,
        any_value(place.z) filter (where place.frame = hit.frame + 90) as z_3s,
        any_value(place.x) filter (where place.frame = hit.frame + 150) as x_5s,
        any_value(place.z) filter (where place.frame = hit.frame + 150) as z_5s,
        any_value(place.x) filter (where place.frame = hit.frame + 300) as x_10s,
        any_value(place.z) filter (where place.frame = hit.frame + 300) as z_10s,
        any_value(place.x) filter (where place.frame = hit.frame + 600) as x_20s,
        any_value(place.z) filter (where place.frame = hit.frame + 600) as z_20s,
        any_value(place.health_pct) filter (where place.frame = hit.frame - 150)
            as health_pct_5s_before
    from hits as hit
    join track as place
        on place.game = hit.game and place.unit_id = hit.unit_id
        and place.frame in (
            hit.frame - 150, hit.frame + 90, hit.frame + 150, hit.frame + 300,
            hit.frame + 600
        )
    group by hit.game, hit.frame, hit.unit_id
),

orders as (
    select hit.game, hit.frame, hit.unit_id,
        min(new.frame) - hit.frame as first_order_after,
        min(new.frame) filter (
            where new.command in (10, 15, 16) and new.x is not null
                and sqrt((new.x - own_start.x) ^ 2 + (new.z - own_start.z) ^ 2)
                    <= sqrt((hit.x - own_start.x) ^ 2 + (hit.z - own_start.z) ^ 2)
                        - getvariable('order_home')
                and sqrt(
                    (new.x - coalesce(place.attacker_x, hit.x)) ^ 2
                    + (new.z - coalesce(place.attacker_z, hit.z)) ^ 2
                ) >= sqrt(
                    (hit.x - coalesce(place.attacker_x, hit.x)) ^ 2
                    + (hit.z - coalesce(place.attacker_z, hit.z)) ^ 2
                ) + getvariable('order_away')
        ) - hit.frame as away_order_after,
        arg_min(new.command, new.frame) as first_order_command,
        -- How much closer to its start, and further from its attacker, the first new
        -- order sends the unit.
        arg_min(
            sqrt((hit.x - own_start.x) ^ 2 + (hit.z - own_start.z) ^ 2)
                - sqrt((new.x - own_start.x) ^ 2 + (new.z - own_start.z) ^ 2),
            new.frame
        ) as first_order_home,
        arg_min(
            sqrt(
                (new.x - coalesce(place.attacker_x, hit.x)) ^ 2
                + (new.z - coalesce(place.attacker_z, hit.z)) ^ 2
            ) - sqrt(
                (hit.x - coalesce(place.attacker_x, hit.x)) ^ 2
                + (hit.z - coalesce(place.attacker_z, hit.z)) ^ 2
            ),
            new.frame
        ) as first_order_away
    from hits as hit
    join attacker_places as place
        on place.game = hit.game and place.frame = hit.frame and place.unit_id = hit.unit_id
    join starts as own_start on own_start.game = hit.game and own_start.team = hit.team
    join new_orders as new
        on new.game = hit.game and new.unit_id = hit.unit_id
        and new.frame > hit.frame - 15 and new.frame <= hit.frame + 600
    group by hit.game, hit.frame, hit.unit_id
),

local_outcome as (
    select hit.game, hit.frame, hit.unit_id,
        coalesce(sum(death.metal) filter (
            where death.ally_team = hit.ally_team and death.frame <= hit.frame + 900
        ), 0) as side_lost_30s,
        coalesce(sum(death.metal) filter (where death.ally_team = hit.ally_team), 0)
            as side_lost_60s,
        coalesce(sum(death.metal) filter (
            where death.ally_team <> hit.ally_team and death.frame <= hit.frame + 900
        ), 0) as enemy_lost_30s,
        coalesce(sum(death.metal) filter (where death.ally_team <> hit.ally_team), 0)
            as enemy_lost_60s
    from hits as hit
    join deaths as death
        on death.game = hit.game and death.frame > hit.frame
        and death.frame <= hit.frame + 1800
        and abs(death.x - hit.x) <= getvariable('radius')
        and abs(death.z - hit.z) <= getvariable('radius')
    where sqrt((death.x - hit.x) ^ 2 + (death.z - hit.z) ^ 2) <= getvariable('radius')
    group by hit.game, hit.frame, hit.unit_id
)

select
    hit.game, hit.frame, hit.unit_id, hit.team, hit.ally_team, hit.unit_def, hit.class,
    hit.metal, hit.max_health, hit.speed, hit.range, hit.retreat_health,
    hit.health_pct, hit.x, hit.z,
    hit.episode, hit.starts_episode, hit.under_threshold, hit.crosses_threshold,
    hit.frames_into_episode,
    hit.damage / nullif(hit.max_health, 0) as damage_1s_share,
    recent.damage_5s / nullif(hit.max_health, 0) as damage_5s_share,
    later.health_pct_5s_before,
    recent.dealt_5s,
    coalesce(near.side_army_metal, 0) as side_army_metal,
    coalesce(near.own_army_metal, 0) as own_army_metal,
    coalesce(near.side_army_units, 0) as side_army_units,
    coalesce(near.seen_enemy_army_metal, 0) as seen_enemy_army_metal,
    coalesce(near.seen_enemy_army_units, 0) as seen_enemy_army_units,
    coalesce(near.radar_enemy_blips, 0) as radar_enemy_blips,
    coalesce(defence.enemy_defence_metal, 0) as enemy_defence_metal,
    sqrt((hit.x - own_start.x) ^ 2 + (hit.z - own_start.z) ^ 2) as home_distance,
    sqrt((hit.x - enemy_start.x) ^ 2 + (hit.z - enemy_start.z) ^ 2) as enemy_home_distance,
    attacker.attacker_x is not null as attacker_placed,
    sqrt(
        (hit.x - attacker.attacker_x) ^ 2 + (hit.z - attacker.attacker_z) ^ 2
    ) as attacker_distance,
    coalesce(near.true_enemy_army_metal, 0) as true_enemy_army_metal,
    recent.death_frame,
    later.x_3s, later.z_3s, later.x_5s, later.z_5s, later.x_10s, later.z_10s, later.x_20s,
    later.z_20s,
    -- How far the unit got from where its attacker stood, and toward its own start.
    sqrt(
        (later.x_3s - coalesce(attacker.attacker_x, own_start.x)) ^ 2
        + (later.z_3s - coalesce(attacker.attacker_z, own_start.z)) ^ 2
    ) - sqrt(
        (hit.x - coalesce(attacker.attacker_x, own_start.x)) ^ 2
        + (hit.z - coalesce(attacker.attacker_z, own_start.z)) ^ 2
    ) as away_3s,
    sqrt(
        (later.x_5s - coalesce(attacker.attacker_x, own_start.x)) ^ 2
        + (later.z_5s - coalesce(attacker.attacker_z, own_start.z)) ^ 2
    ) - sqrt(
        (hit.x - coalesce(attacker.attacker_x, own_start.x)) ^ 2
        + (hit.z - coalesce(attacker.attacker_z, own_start.z)) ^ 2
    ) as away_5s,
    sqrt(
        (later.x_10s - coalesce(attacker.attacker_x, own_start.x)) ^ 2
        + (later.z_10s - coalesce(attacker.attacker_z, own_start.z)) ^ 2
    ) - sqrt(
        (hit.x - coalesce(attacker.attacker_x, own_start.x)) ^ 2
        + (hit.z - coalesce(attacker.attacker_z, own_start.z)) ^ 2
    ) as away_10s,
    sqrt(
        (later.x_20s - coalesce(attacker.attacker_x, own_start.x)) ^ 2
        + (later.z_20s - coalesce(attacker.attacker_z, own_start.z)) ^ 2
    ) - sqrt(
        (hit.x - coalesce(attacker.attacker_x, own_start.x)) ^ 2
        + (hit.z - coalesce(attacker.attacker_z, own_start.z)) ^ 2
    ) as away_20s,
    sqrt((hit.x - own_start.x) ^ 2 + (hit.z - own_start.z) ^ 2)
        - sqrt((later.x_3s - own_start.x) ^ 2 + (later.z_3s - own_start.z) ^ 2) as home_3s,
    sqrt((hit.x - own_start.x) ^ 2 + (hit.z - own_start.z) ^ 2)
        - sqrt((later.x_5s - own_start.x) ^ 2 + (later.z_5s - own_start.z) ^ 2) as home_5s,
    sqrt((hit.x - own_start.x) ^ 2 + (hit.z - own_start.z) ^ 2)
        - sqrt((later.x_10s - own_start.x) ^ 2 + (later.z_10s - own_start.z) ^ 2)
        as home_10s,
    sqrt((hit.x - own_start.x) ^ 2 + (hit.z - own_start.z) ^ 2)
        - sqrt((later.x_20s - own_start.x) ^ 2 + (later.z_20s - own_start.z) ^ 2)
        as home_20s,
    orders.first_order_after,
    orders.away_order_after,
    orders.first_order_command,
    orders.first_order_home,
    orders.first_order_away,
    recent.dealt_next_30s,
    recent.dealt_next_60s,
    recent.fought_again_after_30s,
    coalesce(outcome.side_lost_30s, 0) as side_lost_30s,
    coalesce(outcome.side_lost_60s, 0) as side_lost_60s,
    coalesce(outcome.enemy_lost_30s, 0) as enemy_lost_30s,
    coalesce(outcome.enemy_lost_60s, 0) as enemy_lost_60s
from hits as hit
join recent using (game, frame, unit_id)
join attacker_places as attacker using (game, frame, unit_id)
left join later_places as later using (game, frame, unit_id)
left join neighbours as near using (game, frame, unit_id)
left join near_defences as defence using (game, frame, unit_id)
left join orders using (game, frame, unit_id)
left join local_outcome as outcome using (game, frame, unit_id)
left join starts as own_start on own_start.game = hit.game and own_start.team = hit.team
left join enemy_starts as enemy_start
    on enemy_start.game = hit.game and enemy_start.team = hit.team;
