-- Only the map samples the ally team had by this decision. The widget packs the
-- first square in the high bit of the first hex digit. Pad a final half-byte.
create or replace temp table samples as
select ally_team, frame, cell, columns,
    unhex(los || if(length(los) % 2, '0', ''))::bit as seen
from coverage
where frame <= (select max(frame) from decisions);

create or replace temp table points as
with dimensions as (
    select cell, columns from samples limit 1
)
select square,
    least((square % columns * cell + cell // 2) // 1024, getvariable('columns') - 1) as cx,
    least((square // columns * cell + cell // 2) // 1024, getvariable('rows') - 1) as cz
from dimensions, range(columns * ceil(getvariable('rows') * 1024 / cell)::integer) as grid(square);

create or replace temp table coverage_cells as
with shares as (
    select ally_team, frame, cx, cz, avg(get_bit(seen, square::integer)) as recent_sight_share
    from samples cross join points
    group by all
)
select *, max(frame) filter (recent_sight_share > 0) over (
    partition by ally_team, cx, cz order by frame
) as last_seen
from shares;

create or replace temp table viewed as
select d.*, t.ally_team, s.frame as snapshot
from decisions as d
join teams as t using (team)
asof left join samples as s on s.ally_team = t.ally_team and s.frame <= d.frame;

-- A unit's class and position are revealed only on direct sight. Mobile units
-- cannot carry a position from before the start of this sight interval.
create or replace temp table observations as
select sight.ally_team, u.unit_id, k.class, k.metal, u.moves, u.x, u.z,
    greatest(sight.from_frame, u.from_frame) as first_frame,
    least(sight.until_frame, u.until_frame, 2147483647) as gone,
    coalesce(u.until_frame <= coalesce(sight.until_frame, 2147483647), false) as ended_in_sight
from sight
join units as u on u.unit_id = sight.unit_id
    and coalesce(sight.until_frame, 2147483647) > u.from_frame
    and coalesce(u.until_frame, 2147483647) > sight.from_frame
join teams as owner on owner.team = u.team and owner.ally_team <> sight.ally_team
join kinds as k using (unit_def)
where sight.sense = 'los' and (not u.moves or k.class = 'commander');

-- A revisit to the sampled square is evidence of absence even when the
-- actual fate of the structure was never observed.
create or replace temp table structures as
with sightings as (
    select *, lead(first_frame) over (
        partition by ally_team, unit_id order by first_frame
    ) as next_sight
    from observations
    where not moves
), squares as (
    select distinct cell, columns from samples
), located as (
    select sightings.*, (z // cell * columns + x // cell)::integer as square
    from sightings cross join squares
)
select located.*, least(next_sight, if(ended_in_sight, gone, null),
    (select min(frame) from samples as s
     where s.ally_team = located.ally_team and s.frame >= located.gone
        and get_bit(s.seen, located.square) = 1), 2147483647) as forget
from located;

create or replace temp table known_cells as
select d.moment, s.x // 1024 as cx, s.z // 1024 as cz,
    ln(1 + sum(s.metal) filter (s.class = 'defence') / 100) as known_enemy_defences,
    ln(1 + sum(s.metal) filter (s.class = 'factory') / 100) as known_enemy_factories,
    ln(1 + sum(s.metal) / 100) as known_enemy_structures,
    min(greatest(0, d.frame - s.gone)) / 36000 as known_structure_age
from viewed as d
join structures as s on s.ally_team = d.ally_team
    and d.frame >= s.first_frame and d.frame < s.forget
group by all;

create or replace temp table commander_cells as
with visible as (
    select d.moment, d.frame, o.unit_id, o.first_frame, v.x, v.z
    from viewed as d
    join observations as o on o.ally_team = d.ally_team and o.class = 'commander'
        and d.frame >= o.first_frame and d.frame < o.gone
    left join entries as v on v.unit_id = o.unit_id and v.ally_team = o.ally_team
        and v.frame = o.first_frame
), placed as (
    select v.moment, if(p.frame >= v.first_frame, p.x, v.x) as x,
        if(p.frame >= v.first_frame, p.z, v.z) as z
    from visible as v
    asof left join positions as p on p.unit_id = v.unit_id and p.frame <= v.frame
)
select moment, x // 1024 as cx, z // 1024 as cz, count(*) as enemy_commander
from placed where x >= 0 and z >= 0 group by all;

create or replace temp table memory_cells as
select d.moment, c.cx, c.cz, c.recent_sight_share,
    if(c.recent_sight_share > 0 or c.last_seen is null, 0, (d.frame - c.last_seen) / 36000) as sight_age,
    c.last_seen is null as never_seen, m.enemy_commander,
    k.known_enemy_defences, k.known_enemy_factories, k.known_enemy_structures, k.known_structure_age
from viewed as d
join coverage_cells as c on c.ally_team = d.ally_team and c.frame = d.snapshot
left join known_cells as k on k.moment = d.moment and k.cx = c.cx and k.cz = c.cz
left join commander_cells as m on m.moment = d.moment and m.cx = c.cx and m.cz = c.cz;
