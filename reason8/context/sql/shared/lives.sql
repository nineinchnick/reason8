-- The lives of the games' units: one row per unit and owner (a unit given to another team
-- starts a new life), with its type and class numbered and its owner's ally team. A life
-- without an end lasts for ever. `unit_order` is the life's place in the units table: a
-- view lists its units in that order.
create or replace temp table lives as
select
    units.match_id,
    units.unit_id,
    units.unit_order,
    units.team,
    coalesce(teams.ally_team, -1) as ally_team,
    case
        when units.unit_def is null or units.unit_def = '' then -1
        else coalesce(unit_types.type, getvariable('radar_type'))
    end as type,
    coalesce(unit_types.class_index, -1) as class_index,
    coalesce(unit_types.is_army, false) as is_army,
    coalesce(units.x, 0)::float as created_x,
    coalesce(units.z, 0)::float as created_z,
    coalesce(units.from_frame, 0) as from_frame,
    coalesce(units.finished_frame, getvariable('never_frame')) as finished_frame,
    coalesce(units.until_frame, getvariable('never_frame')) as until_frame,
    coalesce(units.moves, true) as moves,
    -- whether the unit id moves is taken from its last life, whichever life is looked at
    last_value(coalesce(units.moves, true)) over (
        partition by units.match_id, units.unit_id
        order by units.from_frame
        rows between unbounded preceding and unbounded following
    ) as moves_in_last_life
from units
left join teams on teams.match_id = units.match_id and teams.team = units.team
left join unit_types on unit_types.unit_def = units.unit_def;

-- The moments to view: a frame of a game and the team that looks, with its ally team.
create or replace temp table moments as
select
    game_moments.match_id,
    game_moments.state_frame as frame,
    game_moments.team,
    teams.ally_team
from game_moments
join teams on teams.match_id = game_moments.match_id and teams.team = game_moments.team;

-- The stretches each unit spent in an ally team's sight or on its radar. A stretch without
-- an end lasts for ever.
create or replace temp table sight_lines as
select
    match_id,
    unit_id,
    ally_team,
    sense = 'los' as in_sight,
    coalesce(from_frame, 0) as from_frame,
    coalesce(until_frame, getvariable('never_frame')) as until_frame
from sight;

-- The snapshots of the places: the lines that say a unit's health, with how far it is
-- built.
create or replace temp table snapshots as
select match_id, unit_id, frame, health_pct, build_pct
from places
where health_pct is not null;
