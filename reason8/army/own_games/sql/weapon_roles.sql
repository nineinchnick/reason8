-- What each weapon number of a set of games is, from ``run_events`` (the games' life
-- events in the order written: game, event_order, frame, kind, unit_id, unit_def, team,
-- attacker, weapon_def, x, z), ``unit_explosions`` (unit_def, name: the lower-case names
-- of its ``explodeas`` and ``selfdestructas``) and ``explosion_reach`` (name, reach: its
-- ``areaofeffect``). The state export has no names for the engine's weapon numbers, and
-- the numbers change with the game version, so they are read from the games scored.
--
-- ``weapon_roles``: one row per weapon number a unit was destroyed by. A unit's own
-- weapon names its shooter in almost every kill, and only one unit type fires it: it is a
-- ``shot``, fired by ``owner_def``. A death explosion never names its attacker, or names
-- several types (a building class shares one): it is an ``explosion``, named by the
-- explosion the types the engine named share most, or without those, the types that died
-- just before its victims near them in at least `neighbour_share` of its kills; its reach
-- is that explosion's plus `reach_margin`, and at least `neighbour_reach`.
-- ``weapon_family``: the unit types whose death can be the weapon's: for a shot its owner,
-- for an explosion every type that explodes as its name, and the types it was named from.
create or replace temp table run_lives as
with numbered as (
    select
        *,
        sum(if(kind = 'created', 1, 0)) over (
            partition by game, unit_id order by event_order
        ) as life
    from run_events
)
select
    game,
    unit_id,
    life,
    arg_min(unit_def, event_order) as unit_def,
    min(frame) as created_frame,
    coalesce(min(frame) filter (where kind = 'destroyed'), 2147483647) as end_frame
from numbered
where life > 0
group by all;

create or replace temp table run_deaths as
select
    death.game,
    death.event_order,
    death.frame,
    death.unit_id,
    death.unit_def,
    death.weapon_def,
    death.attacker,
    death.x,
    death.z,
    shooter.unit_def as attacker_def
from run_events as death
left join run_lives as shooter
    on shooter.game = death.game
    and shooter.unit_id = death.attacker
    and death.frame between shooter.created_frame and shooter.end_frame
where death.kind = 'destroyed' and death.weapon_def >= 0
qualify row_number() over (
    partition by death.game, death.event_order order by shooter.created_frame desc
) = 1;

create or replace temp table weapon_kills as
select
    weapon_def,
    count(*) as kills,
    count(*) filter (where attacker < 0) / count(*) as unnamed_share,
    count(distinct attacker_def) as owner_types,
    any_value(attacker_def) filter (where attacker_def is not null) as owner_def
from run_deaths
group by weapon_def;

create or replace temp table weapon_neighbours as
with unnamed as (
    select * from run_deaths where attacker < 0
),
near as (
    select distinct victim.weapon_def, victim.game, victim.event_order, source.unit_def
    from unnamed as victim
    join run_events as source
        on source.game = victim.game
        and source.kind = 'destroyed'
        and source.event_order < victim.event_order
        and source.frame >= victim.frame - getvariable('explosion_frames')
        and (source.x - victim.x) ** 2 + (source.z - victim.z) ** 2
            <= getvariable('neighbour_reach') ** 2
)
select
    near.weapon_def,
    near.unit_def,
    count(*) / any_value(totals.kills) as share
from near
join (select weapon_def, count(*) as kills from unnamed group by all) as totals using (weapon_def)
group by all
having count(*) / any_value(totals.kills) >= getvariable('neighbour_share');

create or replace temp table weapon_namers as
select distinct death.weapon_def, death.attacker_def as unit_def
from run_deaths as death
where death.attacker_def is not null
union all
select neighbour.weapon_def, neighbour.unit_def
from weapon_neighbours as neighbour
where not exists (
    select 1 from run_deaths as named
    where named.weapon_def = neighbour.weapon_def and named.attacker_def is not null
);

create or replace temp table weapon_roles as
with kinds as (
    select
        weapon_def,
        if(
            unnamed_share >= getvariable('unnamed_share') or owner_types <> 1,
            'explosion',
            'shot'
        ) as role,
        owner_def
    from weapon_kills
),
named as (
    select weapon_def, name
    from (
        select namer.weapon_def, explosion.name, count(*) as types
        from weapon_namers as namer
        join unit_explosions as explosion using (unit_def)
        group by all
    )
    qualify row_number() over (partition by weapon_def order by types desc, name) = 1
)
select
    kinds.weapon_def,
    kinds.role,
    if(kinds.role = 'shot', kinds.owner_def, null) as owner_def,
    if(kinds.role = 'explosion', named.name, null) as name,
    if(
        kinds.role = 'explosion',
        greatest(
            getvariable('neighbour_reach'),
            coalesce(reach.reach + getvariable('reach_margin'), 0)
        ),
        getvariable('shot_reach')
    ) as reach
from kinds
left join named using (weapon_def)
left join explosion_reach as reach using (name);

create or replace temp table weapon_family as
select weapon_def, owner_def as unit_def
from weapon_roles
where role = 'shot'
union
select role.weapon_def, explosion.unit_def
from weapon_roles as role
join unit_explosions as explosion using (name)
where role.role = 'explosion'
union
select namer.weapon_def, namer.unit_def
from weapon_namers as namer
join weapon_roles as role using (weapon_def)
where role.role = 'explosion';
