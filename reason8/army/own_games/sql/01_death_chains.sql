-- Who each death counts for, from ``destroyed`` (every destroyed event: event_order,
-- frame, unit_id, unit_def, team, attacker, by_team, weapon_def, built, reclaimed, x, z),
-- ``built_by`` (every created event: unit_id, frame, builder or null), ``teams``,
-- ``weapon_owners`` (the game version's weapon table, `chains.read_weapons`),
-- ``crawling_bombs``, ``damage``, ``first_hits``, ``ownership`` (``00_ownership.sql``),
-- ``deaths_of`` (the deaths `Deaths.of` counts) and ``death_costs``.
--
-- The engine names no destroyer for a unit killed by a death explosion, by a shot that
-- landed after its shooter died, by its factory's death, a crash, decay or a gadget.
-- `Deaths.of` gives such a death to the enemy that hurt it within 30 s, which also credits
-- the enemy with a chain of explosions our own side started. The score says how the fight
-- between the two sides went, so here a death without a named destroyer is a loss in the
-- fight when the chain of deaths behind it holds a unit or an action of the other side: the
-- other side destroyed a unit whose explosion is in the chain, a unit of the other side is
-- itself one of the explosions (whoever destroyed it), or the other side's shot, bomb or
-- hit on a crashing aircraft is in it. When everything behind it is its own side's or not
-- known (a self-destruct, its own fire, its own aircraft that nobody hit, a root that
-- cannot be traced), it counts for nobody.
--
-- ``death_steps``: one row per death with its own cause; when that cause is another death,
-- the death it follows (``source_order``) and the next fitting one (``second_order``); and
-- the action of a side it holds (``actor``, of ``actor_ally``, at ``actor_frame``):
--   ``named``: the engine named the destroyer, the action;
--   ``explosion``: a weapon a unit type dies or destroys itself with: the nearest death
--   before it, by time then place, of a finished unit of such a type, within the weapon's
--   radius and `explosion_margin` and `explosion_frames`, written before it;
--   ``shot``: a weapon a unit type fires, of a shooter that died: the nearest death before
--   it of such a type within `shot_reach` and `shot_frames`, whose shot is the action, at
--   the shooter's death, the last frame it can have fired; the chain does not go on to
--   what destroyed the shooter;
--   ``factory``: under construction when its factory died (damage type 15): the death in
--   the same frame of the builder of its present life, which the engine writes just after
--   the unit's;
--   ``crash``: an aircraft crashed (8): the last hit of the other side in the 30 s
--   (`hit_before`) before the crash, of the aircraft's present life and owner, is the
--   action. The export does not write when an aircraft starts to fall (the game makes it
--   neutral then), so a hit while it fell counts too: that is an approximation. The export
--   sums damage per interval, so it cannot say who hit last within one: of the attackers at
--   the last frame written, the one that did the aircraft the most damage there is taken,
--   and the lowest unit number of those tied on it, so that the choice repeats;
--   ``bomb``: a crawling bomb detonated (17), its own side's action, and spent;
--   ``own order``: self-destructed (10), a kamikaze (18) or another unit script (17), its
--   own side's action;
--   ``untraceable``: a weapon number the table has no unit type for;
--   ``decay``, ``lua``, ``reclaimed``, ``other``: no action (19, 21, reclaimed, the rest).
-- ``death_walks``: every death's chain, the death itself at 0 links, then each source in
-- turn, until a death has no source or its source is in the chain already (a factory's
-- death comes after the unit's it was building, so it could be found as an explosion's
-- source of that unit).
-- ``death_credits``: the units and actions of every chain, the unit of each death before
-- the action that destroyed it.
-- ``death_causes``: every death with the side its chain counts for (``owner_ally``, the
-- other side's nearest unit or action in the chain, ``credit_kind`` and ``credit_cause``
-- say which), the unit credited (``attacker``) and the frame of its action
-- (``action_frame``); ``counted`` when there is one, ``spent`` for a detonated bomb. How
-- the chain began (``start_cause``, ``root_ally``, the side of the action at its root) and
-- in how many links; ``counted_by_root`` is what the rule before counted: a chain whose
-- root action was the other side's. ``ambiguous`` when a step had a second fitting death
-- (or shooter); ``flips`` when taking it at some one step instead would change whether the
-- death counts, ``flips_first`` when that holds at the first such step.
-- ``deaths``: what the missions count: `Deaths.of`'s deaths with a destroyer the engine
-- named as they are, the counted deaths without one, and each detonated bomb as its own
-- side's loss, which nobody destroyed. `Deaths.of`'s own rows do not say which had a named
-- destroyer (it fills in the enemy that last hurt the others), so the destroyed events
-- do.
create or replace temp table death_sides as
select team, ally_team as ally from teams;

create or replace temp table death_steps as
with weapon_kinds as (
    select
        weapon_def,
        if(bool_or(role <> 'shot'), 'explosion', 'shot') as kind
    from weapon_owners
    group by all
),
typed as (
    select
        death.*,
        side.ally,
        case
            when death.reclaimed then 'reclaimed'
            when death.by_team >= 0 then 'named'
            when death.weapon_def >= 0 and weapon.kind = 'explosion' then 'explosion'
            when death.weapon_def >= 0 and weapon.kind = 'shot' then 'shot'
            when death.weapon_def >= 0 then 'untraceable'
            when death.weapon_def = -15 then 'factory'
            when death.weapon_def = -8 then 'crash'
            when death.weapon_def = -17 and bomb.unit_def is not null then 'bomb'
            when death.weapon_def in (-10, -17, -18) then 'own order'
            when death.weapon_def = -19 then 'decay'
            when death.weapon_def = -21 then 'lua'
            else 'other'
        end as cause
    from destroyed as death
    join death_sides as side using (team)
    left join weapon_kinds as weapon using (weapon_def)
    left join crawling_bombs as bomb using (unit_def)
),
fitting as (
    select
        death.event_order,
        source.event_order as source_order,
        row_number() over (
            partition by death.event_order
            order by
                death.frame - source.frame,
                (source.x - death.x) ** 2 + (source.z - death.z) ** 2,
                source.event_order desc
        ) as rank
    from typed as death
    join destroyed as source
        on source.event_order < death.event_order
        and source.frame >= death.frame - if(
            death.cause = 'shot', getvariable('shot_frames'), getvariable('explosion_frames')
        )
    where death.cause in ('explosion', 'shot')
        and exists (
            select 1
            from weapon_owners as owner
            where owner.weapon_def = death.weapon_def
                and owner.unit_def = source.unit_def
                and if(
                    death.cause = 'shot',
                    owner.role = 'shot'
                        and (source.x - death.x) ** 2 + (source.z - death.z) ** 2
                            <= getvariable('shot_reach') ** 2,
                    owner.role <> 'shot'
                        and source.built
                        and (source.x - death.x) ** 2 + (source.z - death.z) ** 2
                            <= (owner.reach + getvariable('explosion_margin')) ** 2
                )
        )
),
current_builder as (
    -- the builder of the life the unit had when its factory died, or none
    select death.event_order, death.frame, built.builder
    from typed as death
    join built_by as built on built.unit_id = death.unit_id and built.frame <= death.frame
    where death.cause = 'factory'
    qualify row_number() over (partition by death.event_order order by built.frame desc) = 1
),
factory as (
    select current.event_order, source.event_order as source_order
    from current_builder as current
    join destroyed as source on source.unit_id = current.builder and source.frame = current.frame
    qualify row_number() over (
        partition by current.event_order order by source.event_order desc
    ) = 1
),
-- an exact first hit carries no amount; the same hit is in the interval's damage too
other_side_hits as (
    select
        hit.unit_id,
        hit.team,
        hit.frame,
        hit.attacker,
        side.ally as attacker_ally,
        sum(hit.damage) as damage
    from (
        select unit_id, team, frame, attacker, attacker_team, damage from damage
        union all
        select unit_id, team, frame, attacker, attacker_team, 0.0 as damage from first_hits
    ) as hit
    join death_sides as side on side.team = hit.attacker_team
    group by all
),
crash_hit as (
    select death.event_order, hit.attacker, hit.attacker_ally, hit.frame
    from typed as death
    join ownership as owner
        on owner.unit_id = death.unit_id
        and owner.team = death.team
        and death.frame between owner.from_frame and owner.until_frame
    join other_side_hits as hit
        on hit.unit_id = death.unit_id
        and hit.team = death.team
        and hit.frame between greatest(
            owner.from_frame, death.frame - getvariable('hit_before')
        ) and death.frame
        and hit.attacker_ally <> death.ally
    where death.cause = 'crash'
    qualify row_number() over (
        partition by death.event_order
        order by owner.from_frame desc, hit.frame desc, hit.damage desc, hit.attacker
    ) = 1
)
select
    death.event_order,
    death.frame,
    death.unit_id,
    death.unit_def,
    death.team,
    death.ally,
    death.cause,
    case
        when death.cause = 'explosion' then first.source_order
        when death.cause = 'factory' then built.source_order
    end as source_order,
    if(death.cause = 'explosion', second.source_order, null) as second_order,
    case death.cause
        when 'named' then death.attacker
        when 'shot' then shooter.unit_id
        when 'crash' then crash.attacker
        when 'bomb' then death.unit_id
        when 'own order' then death.unit_id
    end as actor,
    case death.cause
        when 'named' then by_side.ally
        when 'shot' then shooter_side.ally
        when 'crash' then crash.attacker_ally
        when 'bomb' then death.ally
        when 'own order' then death.ally
    end as actor_ally,
    case death.cause
        when 'named' then death.frame
        when 'shot' then shooter.frame
        when 'crash' then crash.frame
        when 'bomb' then death.frame
        when 'own order' then death.frame
    end as actor_frame,
    second_shooter_side.ally as second_actor_ally
from typed as death
left join fitting as first on first.event_order = death.event_order and first.rank = 1
left join fitting as second on second.event_order = death.event_order and second.rank = 2
left join factory as built on built.event_order = death.event_order
left join destroyed as shooter
    on death.cause = 'shot' and shooter.event_order = first.source_order
left join death_sides as shooter_side on shooter_side.team = shooter.team
left join destroyed as second_shooter
    on death.cause = 'shot' and second_shooter.event_order = second.source_order
left join death_sides as second_shooter_side on second_shooter_side.team = second_shooter.team
left join death_sides as by_side on by_side.team = death.by_team
left join crash_hit as crash on crash.event_order = death.event_order;

create or replace temp table death_walks as
with recursive walk(event_order, node_order, links, visited) as (
    select event_order, event_order, 0, [event_order] from death_steps
    union all
    select
        walk.event_order,
        step.source_order,
        walk.links + 1,
        list_append(walk.visited, step.source_order)
    from walk
    join death_steps as step on step.event_order = walk.node_order
    where step.source_order is not null and not list_contains(walk.visited, step.source_order)
)
select event_order, node_order, links from walk;

-- ``part`` 0 is a death's unit, 1 the action that destroyed it, which came first
create or replace temp table death_credits as
select
    walk.event_order,
    walk.links,
    0 as part,
    'unit' as credit_kind,
    step.cause as credit_cause,
    step.ally as credit_ally,
    step.unit_id as attacker,
    step.frame as action_frame
from death_walks as walk
join death_steps as step on step.event_order = walk.node_order
union all
select
    walk.event_order,
    walk.links,
    1 as part,
    'action' as credit_kind,
    step.cause as credit_cause,
    step.actor_ally as credit_ally,
    step.actor as attacker,
    step.actor_frame as action_frame
from death_walks as walk
join death_steps as step on step.event_order = walk.node_order
where step.actor_ally is not null;

create or replace temp table death_causes as
with fight as (
    -- the other side's nearest unit or action in each death's chain
    select credit.*
    from death_credits as credit
    join death_steps as victim using (event_order)
    where credit.credit_ally <> victim.ally
    qualify row_number() over (
        partition by credit.event_order order by credit.links, credit.part
    ) = 1
),
started as (
    select walk.event_order, walk.links, step.cause as start_cause, step.actor_ally as root_ally
    from death_walks as walk
    join death_steps as step on step.event_order = walk.node_order
    qualify row_number() over (partition by walk.event_order order by walk.links desc) = 1
),
chain_allies as (
    select event_order, list_distinct(list(credit_ally)) as allies
    from death_credits
    group by all
),
alternatives as (
    -- each step with a second fitting death or shooter, taken in place of the first: the
    -- chain up to that step stays, what lies beyond it is the second's chain
    select
        walk.event_order,
        walk.links,
        coalesce(
            fight.links < walk.links or (fight.links = walk.links and fight.part = 0), false
        ) as counted_before,
        coalesce(
            if(
                step.second_order is not null,
                len(list_filter(second.allies, lambda ally: ally <> victim.ally)) > 0,
                step.second_actor_ally <> victim.ally
            ),
            false
        ) as counted_beyond,
        fight.event_order is not null as counted
    from death_walks as walk
    join death_steps as step on step.event_order = walk.node_order
    join death_steps as victim on victim.event_order = walk.event_order
    left join fight on fight.event_order = walk.event_order
    left join chain_allies as second on second.event_order = step.second_order
    where step.second_order is not null or step.second_actor_ally is not null
),
sensitivity as (
    select
        event_order,
        bool_or((counted_before or counted_beyond) <> counted) as flips,
        arg_min((counted_before or counted_beyond) <> counted, links) as flips_first
    from alternatives
    group by all
)
select
    step.event_order,
    step.frame,
    step.unit_id,
    step.unit_def,
    step.team,
    step.ally,
    step.cause,
    started.start_cause,
    started.links,
    started.root_ally,
    fight.credit_ally as owner_ally,
    fight.credit_kind,
    fight.credit_cause,
    fight.links as credit_links,
    coalesce(fight.attacker, if(step.cause = 'bomb', step.unit_id, null)) as attacker,
    coalesce(fight.action_frame, if(step.cause = 'bomb', step.frame, null)) as action_frame,
    fight.event_order is not null as counted,
    coalesce(started.root_ally <> step.ally, false) as counted_by_root,
    step.cause = 'bomb' as spent,
    sensitivity.event_order is not null as ambiguous,
    coalesce(sensitivity.flips, false) as flips,
    coalesce(sensitivity.flips_first, false) as flips_first
from death_steps as step
join started using (event_order)
left join fight using (event_order)
left join sensitivity using (event_order);

create or replace temp table deaths as
select *
from deaths_of as decided
where exists (
    select 1
    from death_steps as step
    where step.cause = 'named' and step.frame = decided.frame and step.unit_id = decided.unit_id
)
union all by name
select
    cause.frame,
    cause.unit_id,
    cause.unit_def,
    cause.team,
    cause.ally,
    if(cause.counted, cause.owner_ally, null) as killer_ally,
    cause.attacker,
    cause.action_frame,
    death.x,
    death.z,
    coalesce(cost.static, false) as static,
    coalesce(cost.extractor, false) as extractor,
    coalesce(cost.finished, false) as finished,
    coalesce(cost.metal, 0) as metal,
    coalesce(cost.value, 0) as value
from death_causes as cause
join destroyed as death using (event_order)
left join death_costs as cost on cost.frame = cause.frame and cost.unit_id = cause.unit_id
where cause.cause <> 'named' and (cause.counted or cause.spent);
