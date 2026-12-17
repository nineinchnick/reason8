-- What each sample's player lost to the enemy before its state frame, by the role of the
-- unit lost (``unit_roles``): its metal in the last minute and the last three, and in the
-- last three by the role of the unit that destroyed it. A unit is lost to the enemy as
-- the army's samples count it (`reason8.analysis.army.lost_to_the_enemy`): an enemy team
-- destroyed it, or the game names no destroyer (a crashed aircraft, a unit its owner blew
-- up, took apart or replaced by its upgrade) and an enemy hit it in the `hit_before_frames`
-- before, which then destroyed it; otherwise it is no loss; of several hits in one frame
-- the last in the table (``hit_order``). The player saw what destroyed it when the
-- attacker was in its ally team's sight or radar in the `attacker_seen_frames` before and
-- the team had it in sight at some time of its life before, since radar shows no type; a
-- unit destroyed by anything else counts as by `unseen_role`. Runs after the
-- team views (``lives``, ``teams``, ``enemy_sightings``) from ``sample_rows``,
-- ``destroyed_units``, ``unit_hits`` and ``unit_traits``, all of one game.
with destroyed as (
    select
        life.match_id,
        life.unit_id,
        life.team,
        life.ally_team,
        life.until_frame as frame,
        life.type,
        destroyed.attacker,
        destroyed.by_team,
        by_teams.ally_team as by_ally_team
    from lives as life
    join destroyed_units as destroyed
        on destroyed.match_id = life.match_id
        and destroyed.unit_id = life.unit_id
        and destroyed.frame = life.until_frame
    left join teams as by_teams
        on by_teams.match_id = destroyed.match_id and by_teams.team = destroyed.by_team
    where not destroyed.reclaimed and life.finished_frame < life.until_frame
),

last_enemy_hits as (
    select
        destroyed.unit_id,
        destroyed.frame,
        first(hit.by order by hit.frame desc, hit.hit_order desc) as attacker
    from destroyed
    join unit_hits as hit
        on hit.match_id = destroyed.match_id
        and hit.unit_id = destroyed.unit_id
        and hit.frame <= destroyed.frame
        and hit.frame > destroyed.frame - getvariable('hit_before_frames')
    join teams as by_teams
        on by_teams.match_id = hit.match_id and by_teams.team = hit.by_team
    where coalesce(destroyed.by_team, -1) < 0 and by_teams.ally_team <> destroyed.ally_team
    group by all
),

losses as (
    select
        destroyed.team,
        destroyed.ally_team,
        destroyed.frame,
        roles.role,
        traits.metal_cost as metal,
        if(coalesce(destroyed.by_team, -1) >= 0, destroyed.attacker, hit.attacker) as attacker
    from destroyed
    left join last_enemy_hits as hit
        on hit.unit_id = destroyed.unit_id and hit.frame = destroyed.frame
    join unit_roles as roles on roles.type = destroyed.type and not roles.enemy
    join unit_traits as traits on traits.type = destroyed.type and not traits.enemy
    where (coalesce(destroyed.by_team, -1) >= 0 and destroyed.by_ally_team <> destroyed.ally_team)
        or hit.unit_id is not null
),

seen_attackers as (
    select losses.frame, losses.team, losses.attacker, any_value(roles.role) as role
    from losses
    join lives as attacker
        on attacker.unit_id = losses.attacker
        and attacker.from_frame <= losses.frame
        and attacker.until_frame >= losses.frame
        and attacker.ally_team >= 0
        and attacker.ally_team <> losses.ally_team
    join enemy_sightings as sighting
        on sighting.viewer_ally_team = losses.ally_team
        and sighting.unit_id = attacker.unit_id
        and sighting.from_frame = attacker.from_frame
        and sighting.seen_from <= losses.frame
        and sighting.seen_until > losses.frame - getvariable('attacker_seen_frames')
    join unit_roles as roles on roles.type = attacker.type and roles.enemy
    where exists (
        select 1
        from enemy_sightings as in_sight
        where
            in_sight.in_sight
            and in_sight.viewer_ally_team = losses.ally_team
            and in_sight.unit_id = attacker.unit_id
            and in_sight.from_frame = attacker.from_frame
            and in_sight.seen_from <= losses.frame
    )
    group by all
),

recent as (
    select
        sample.sample_index,
        sample.state_frame - losses.frame as age,
        losses.role,
        losses.metal,
        coalesce(seen.role, getvariable('unseen_role')) as attacker_role
    from sample_rows as sample
    join losses
        on losses.team = sample.team
        and losses.frame <= sample.state_frame
        and losses.frame > sample.state_frame - getvariable('long_frames')
    left join seen_attackers as seen
        on seen.frame = losses.frame
        and seen.team = losses.team
        and seen.attacker = losses.attacker
)

select sample_index, 'lost_short' as kind, role, sum(metal) as metal
from recent
where age < getvariable('short_frames')
group by all
union all
select sample_index, 'lost_long', role, sum(metal)
from recent
group by all
union all
select sample_index, 'lost_to_long', attacker_role, sum(metal)
from recent
group by all
order by sample_index, kind, role;
