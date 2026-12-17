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

-- A fresh sighting starts with its entry point and unknown health. Only a position
-- sampled during that stretch can replace it, including on the entry frame itself.
create or replace temp table enemy_positions as
with stretches as (
    select sight.ally_team, sight.in_sight, sight.unit_id, life.from_frame,
        sight.from_frame as entered, greatest(sight.from_frame, life.from_frame) as first_frame,
        least(sight.until_frame, life.until_frame) as until_frame,
        life.created_x, life.created_z
    from sight_lines as sight
    join general_lives as life
        on life.unit_id = sight.unit_id
        and life.from_frame < sight.until_frame and life.until_frame > sight.from_frame
        and life.ally_team <> sight.ally_team and life.ally_team >= 0
),
observed as (
    select sight.ally_team, sight.in_sight, sight.unit_id, sight.from_frame,
        sight.first_frame as frame, coalesce(entry.x, sight.created_x) as x,
        coalesce(entry.z, sight.created_z) as z, null as health_pct, false as sampled
    from stretches as sight
    left join sight_entries as entry
        on entry.ally_team = sight.ally_team and entry.in_sight = sight.in_sight
        and entry.unit_id = sight.unit_id and entry.frame = sight.entered
    union all
    select sight.ally_team, sight.in_sight, sight.unit_id, sight.from_frame,
        position.frame, position.x, position.z, position.health_pct, true
    from stretches as sight
    join positions as position
        on position.unit_id = sight.unit_id
        and position.frame >= sight.first_frame and position.frame < sight.until_frame
)
select * exclude (sampled)
from observed
qualify row_number() over (
    partition by ally_team, in_sight, unit_id, from_frame, frame
    order by sampled desc, x, z, health_pct
) = 1;
