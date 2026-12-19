-- The friendly units at the library's moments one by one, for the bot check to tell a
-- unit the library counts one cell over from a fault (`general_inputs.explained_by_middles`).
-- Each unit stands where the training places it (`friendly_placed` of
-- `reason8/army/sql/general/06_cells.sql`), in map units, with its type and what it adds to
-- each channel of `friendly_cells` and `class_cells` there. Run after 06_cells.sql; the
-- check requires these parts to add up to the training's cells, so that the two rules of
-- what a unit adds cannot part unseen. Only units within `edge_reach` map units of a cell
-- edge are kept: no other unit can stand across one.
create or replace temp table friendly_units as
select
    moment.team as viewer,
    moment.frame,
    life.unit_id,
    unit_types.unit_def,
    life.team = moment.team as own,
    life.class,
    life.metal,
    life.extractor,
    life.is_army,
    life.is_scout,
    placed_coordinate(position.frame, position.x, life.from_frame, life.created_x) as x,
    placed_coordinate(position.frame, position.z, life.from_frame, life.created_z) as z
from moments as moment
join general_lives as life
    on life.ally_team = moment.ally_team
    and life.available_frame <= moment.frame and life.until_frame > moment.frame
join lives as unit_life
    on unit_life.unit_id = life.unit_id and unit_life.from_frame = life.from_frame
join unit_types on unit_types.type = unit_life.type
asof left join positions as position
    on position.unit_id = life.unit_id and position.frame <= moment.frame;

create or replace temp table friendly_parts as
select viewer as team, frame, unit_id, unit_def, x, z, cell_of(x, z) as cell, name, value
from (
    unpivot (
        select
            viewer, frame, unit_id, unit_def, x, z,
            if(own and is_army, metal, null)::double as own_army,
            if(own and is_scout, metal, null)::double as own_scouts,
            if(not own and (is_army or is_scout), metal, null)::double as ally_army,
            if(own and extractor, 1, null)::double as own_extractors,
            if(not own and extractor, 1, null)::double as ally_extractors,
            if(own and class = 'builder', 1, null)::double as own_builders,
            if(own and class = 'commander', 1, null)::double as own_commander,
            if(own and class in ('factory', 'structure', 'defence') and not extractor, metal, null)
                ::double as own_structures,
            if(not own and class in ('factory', 'structure', 'defence') and not extractor, metal, null)
                ::double as ally_structures
        from friendly_units
    ) on columns(* exclude (viewer, frame, unit_id, unit_def, x, z)) into name name value value
    union all
    select viewer, frame, unit_id, unit_def, x, z, if(own, 'own_', 'ally_') || class, metal::double
    from friendly_units
    where is_army
);

-- The cells where the parts do not add up to the training's: none, or the check stops.
create or replace temp table friendly_parts_unmatched as
with parts as (
    select team, frame, cell.cx, cell.cz, name, sum(value) as value
    from friendly_parts
    group by all
),
training as (
    select team, frame, cx, cz, name, value from friendly_cells where value <> 0
    union all
    -- its enemy classes come from `enemy_placed`, not from these units
    select team, frame, cx, cz, name, value from class_cells
    where value <> 0 and not starts_with(name, 'enemy_')
)
select team, frame, cx, cz, name, parts.value as parts, training.value as training
from parts
full join training using (team, frame, cx, cz, name)
where abs(coalesce(parts.value, 0) - coalesce(training.value, 0)) > 1e-6;

create or replace temp table friendly_near_edges as
select team, frame, unit_id, unit_def, x, z, cell.cx as cx, cell.cz as cz, name, value
from friendly_parts
where least(
    x - cell.cx * getvariable('cell'), (cell.cx + 1) * getvariable('cell') - x,
    z - cell.cz * getvariable('cell'), (cell.cz + 1) * getvariable('cell') - z
) <= getvariable('edge_reach');

-- The training's cells, in metal or counts before they are logged, of each channel at
-- each moment a unit near an edge counts in: the check moves whole units in these, so
-- that the logarithms' rounding cannot leave metal behind.
create or replace temp table friendly_edge_totals as
with training as (
    select team, frame, cx, cz, name, value from friendly_cells where value <> 0
    union all
    select team, frame, cx, cz, name, value from class_cells
    where value <> 0 and not starts_with(name, 'enemy_')
)
select team, frame, cx, cz, name, value
from training
semi join (select distinct team, frame, name from friendly_near_edges) using (team, frame, name);
