-- Every unit life with what the general counts it as: its class and metal from the
-- unit classes, the cell it was created in, and whether it is the player's army
-- (army classes without scouts), a scout, an extractor or a builder.
create or replace temp macro cell_of(x, z) as
    struct_pack(
        cx := least(greatest(floor(x / getvariable('cell'))::integer, 0), getvariable('columns') - 1),
        cz := least(greatest(floor(z / getvariable('cell'))::integer, 0), getvariable('rows') - 1)
    );

create or replace temp table general_lives as
select
    life.unit_id,
    life.from_frame,
    life.finished_frame,
    -- A transfer preserves the original finish time, even for later owners.
    greatest(life.from_frame, life.finished_frame) as available_frame,
    life.until_frame,
    life.team,
    life.ally_team,
    life.moves,
    life.created_x,
    life.created_z,
    coalesce(kind.class, 'other') as class,
    coalesce(kind.metal, 0)::float as metal,
    coalesce(kind.extractor, false) as extractor,
    coalesce(kind.class in (select unnest(getvariable('army_classes'))), false) as is_army,
    coalesce(kind.class = 'scout', false) as is_scout
from lives as life
join unit_types using (type)
left join kinds as kind on kind.unit_def = unit_types.unit_def;

-- Each team's start: where its first commander was created.
create or replace temp table starts as
select team, ally_team, arg_min(created_x, from_frame) as x, arg_min(created_z, from_frame) as z
from general_lives
where class = 'commander' and ally_team >= 0
group by team, ally_team;

-- Where a moving unit is at a frame: its last position up to the frame in the life,
-- else where it was created.
create or replace temp macro placed_coordinate(
    position_frame, position_coordinate, from_frame, created_coordinate
) as
    if(position_frame >= from_frame, position_coordinate, created_coordinate)::float;
