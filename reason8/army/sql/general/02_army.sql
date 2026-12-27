-- Every unit life with what the general counts it as: its class and metal from the
-- unit classes, the cell it was created in, and whether it is the player's army
-- (army classes without scouts), a scout, an extractor or a builder. `general_lives` has
-- each unit as its own side knows it, `shown_lives` as an enemy does.
create or replace temp macro cell_of(x, z) as
    struct_pack(
        cx := least(greatest(floor(x / getvariable('cell'))::integer, 0), getvariable('columns') - 1),
        cz := least(greatest(floor(z / getvariable('cell'))::integer, 0), getvariable('rows') - 1)
    );

-- What each type is to an enemy. The engine shows an enemy some types as another
-- (`shown_as`), in sight and on radar: a pop-up tower as a piece of wall, a decoy commander
-- as the commander.
create or replace temp table shown_kinds as
select kind.unit_def, shown.* exclude (unit_def, shown_as)
from kinds as kind
join kinds as shown on shown.unit_def = coalesce(kind.shown_as, kind.unit_def);

create or replace temp macro lives_counted_by(kinds_table) as table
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
left join query_table(kinds_table) as kind on kind.unit_def = unit_types.unit_def;

create or replace temp table general_lives as from lives_counted_by('kinds');
create or replace temp table shown_lives as from lives_counted_by('shown_kinds');

-- Each team's start: where its first commander was created.
create or replace temp table starts as
select team, ally_team, arg_min(created_x, from_frame) as x, arg_min(created_z, from_frame) as z
from general_lives
where class = 'commander' and ally_team >= 0
group by team, ally_team;

-- The enemy starts a team knows: the map's start spots on the side it does not hold. An
-- ally team holds the side whose spots lie nearest to its own teams' starts. Which spot
-- each enemy took is known only once seen, so every spot of that side is a start.
create or replace temp table enemy_starts as
with spots as (
    select side, spot, x, z
    from read_parquet(getvariable('start_spots_file'))
    where match_id = getvariable('game')
),
nearest as (
    select start.ally_team, start.team, spot.side,
        min(sqrt(pow(spot.x - start.x, 2) + pow(spot.z - start.z, 2))) as distance
    from starts as start
    cross join spots as spot
    group by all
),
held as (
    select ally_team, arg_min(side, (distance, side)) as side
    from (select ally_team, side, sum(distance) as distance from nearest group by all)
    group by ally_team
)

select held.ally_team, spot.spot, spot.x, spot.z
from held
join spots as spot on spot.side <> held.side;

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
