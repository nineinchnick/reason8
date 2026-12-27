-- The cells the library can count a unit in besides the one the queries count it in: run
-- after `06_cells.sql` and `08_knowledge.sql` of `reason8/army/sql/general`.
--
-- The engine gives an AI the middle of a unit's model, cut to whole map units, and the
-- export gives the unit's base, cut the same way. How far the two can lie apart is known
-- from the model (`middle_reach`: unit_def, reach), but not in which direction, as neither
-- side records which way a unit faces or tilts. `edge_cells` therefore has every cell the
-- middle can fall in, for the units whose middle can fall in more than one: per moment,
-- cell and quantity, what of the queries' value could stand elsewhere (`leaving`) and what
-- of other cells' values could stand here (`entering`).
create or replace temp table placed_near_edges as
with friends as (
    select
        moment.team,
        moment.frame,
        if(life.team = moment.team, 'own', 'ally') as side,
        life.class,
        life.metal,
        life.is_army,
        life.is_scout,
        life.extractor,
        if(life.moves, null, life.building) as building,
        coalesce(middle.reach, 0) as reach,
        placed_coordinate(position.frame, position.x, life.from_frame, life.created_x) as x,
        placed_coordinate(position.frame, position.z, life.from_frame, life.created_z) as z
    from moments as moment
    join knowledge_lives as life
        on life.ally_team = moment.ally_team
        and life.available_frame <= moment.frame and life.until_frame > moment.frame
    join lives on lives.unit_id = life.unit_id and lives.from_frame = life.from_frame
    join unit_types using (type)
    left join middle_reach as middle on middle.unit_def = unit_types.unit_def
    asof left join positions as position
        on position.unit_id = life.unit_id and position.frame <= moment.frame
),
-- the quantities of `friendly_cells`, `class_cells` and `structure_cells`
friendly_quantities as (
    select team, frame, x, z, reach, unnest([
        {'name': side || '_army', 'value': metal,
            'counted': is_army or (side = 'ally' and is_scout)},
        {'name': side || '_' || class, 'value': metal, 'counted': is_army},
        {'name': 'own_scouts', 'value': metal, 'counted': side = 'own' and is_scout},
        {'name': 'own_builders', 'value': 1, 'counted': side = 'own' and class = 'builder'},
        {'name': 'own_commander', 'value': 1, 'counted': side = 'own' and class = 'commander'},
        {'name': side || '_extractors', 'value': 1, 'counted': extractor},
        {'name': side || '_structures', 'value': metal,
            'counted': class in ('factory', 'structure', 'defence') and not extractor},
        {'name': side || '_buildings_' || building, 'value': metal,
            'counted': building is not null}
    ], recursive := true)
    from friends
),
-- those of `enemy_buildings`
enemy_quantities as (
    select
        sighted.viewer_team as team,
        sighted.frame,
        life.created_x as x,
        life.created_z as z,
        coalesce(middle.reach, 0) as reach,
        'enemy_seen_buildings_' || life.building as name,
        life.metal as value
    from enemies_in_view as sighted
    join shown_knowledge_lives as life
        on life.unit_id = sighted.unit_id and life.from_frame = sighted.from_frame
    join lives on lives.unit_id = life.unit_id and lives.from_frame = life.from_frame
    join unit_types using (type)
    left join middle_reach as middle on middle.unit_def = unit_types.unit_def
    where sighted.in_sight and not life.moves and life.building is not null
    union all
    select
        remembered.team,
        remembered.frame,
        remembered.x,
        remembered.z,
        coalesce(middle.reach, 0),
        'enemy_remembered_buildings_' || kind.building,
        kind.metal
    from view_remembered as remembered
    join type_kinds as kind using (type)
    join unit_types using (type)
    left join middle_reach as middle on middle.unit_def = unit_types.unit_def
    where not remembered.moves and remembered.class >= 0 and kind.building is not null
),
quantities as (
    select team, frame, x, z, reach, name, value from friendly_quantities where counted
    union all
    select team, frame, x, z, reach, name, value from enemy_quantities
)

-- the base lies less than one map unit past its whole number
select
    team,
    frame,
    name,
    value,
    cell_of(x, z) as cell,
    cell_of(
        x - reach - getvariable('place_rounding'), z - reach - getvariable('place_rounding')
    ) as lowest,
    cell_of(
        x + reach + 1 - getvariable('place_rounding'), z + reach + 1 - getvariable('place_rounding')
    ) as highest
from quantities
where lowest <> highest;

create or replace temp table edge_cells as
select
    unit.team,
    unit.frame,
    unit.name,
    x.cx,
    z.cz,
    coalesce(sum(value) filter (x.cx = unit.cell.cx and z.cz = unit.cell.cz), 0) as leaving,
    coalesce(sum(value) filter (x.cx <> unit.cell.cx or z.cz <> unit.cell.cz), 0) as entering
from placed_near_edges as unit
cross join lateral (select unnest(range(unit.lowest.cx, unit.highest.cx + 1)) as cx) as x
cross join lateral (select unnest(range(unit.lowest.cz, unit.highest.cz + 1)) as cz) as z
group by all;
