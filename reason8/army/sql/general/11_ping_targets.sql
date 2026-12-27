-- What the general's pings predict, per ally team, frame and cell: rows of
-- `ping_targets` are the cells where a ping would come true. They are read from the
-- whole state of the game, not from what the team saw. "Here" is a cell and its eight
-- neighbours. Run after `03_snapshots.sql` and once `moments` holds the final moments.
create or replace temp table ping_moments as
select distinct ally_team, frame
from moments;

create or replace temp macro ping_cells(cells) as table (
    -- each cell's metal counted for every cell of the map it is "here" for
    select * exclude (cx, cz), cx + dx.step as cx, cz + dz.step as cz
    from query_table(cells)
    cross join (values (-1), (0), (1)) as dx(step)
    cross join (values (-1), (0), (1)) as dz(step)
    where cx + dx.step between 0 and getvariable('columns') - 1
        and cz + dz.step between 0 and getvariable('rows') - 1
);

create or replace temp table losses as
select hurt.frame, team.ally_team, hurt.metal, cell_of(hurt.x, hurt.z).cx as cx,
    cell_of(hurt.x, hurt.z).cz as cz,
    hurt.class in (select unnest(getvariable('army_classes'))) as is_army
from hurt
join teams as team using (team)
where hurt.how = 'lost';

-- The value each side lost here in the `ping_frames` after a moment, and the army the
-- enemy lost here in as many frames before it.
create or replace temp table losses_here as
select moment.ally_team, moment.frame, loss.cx, loss.cz,
    coalesce(sum(loss.metal) filter (
        loss.frame > moment.frame and loss.ally_team = moment.ally_team), 0) as own_after,
    coalesce(sum(loss.metal) filter (
        loss.frame > moment.frame and loss.ally_team <> moment.ally_team), 0) as enemy_after,
    coalesce(sum(loss.metal) filter (
        loss.frame <= moment.frame and loss.ally_team <> moment.ally_team and loss.is_army), 0)
        as enemy_army_before
from ping_moments as moment
join ping_cells('losses') as loss
    on loss.frame > moment.frame - getvariable('ping_frames')
    and loss.frame <= moment.frame + getvariable('ping_frames')
group by all;

-- Every frame where unit positions are sampled: the consistent 5 s snapshot
-- schedule (independent of any player's decisions), each decision moment frame,
-- and each moment's exact +60 s deadline. Intermediate checks use `is_snapshot`
-- only so unrelated decisions never alter another moment's target.
create or replace temp table ping_check_frames as
with raw as (
    select frame, true as is_snapshot, false as is_moment from snapshot_frames
    union all
    select frame, false as is_snapshot, true as is_moment from ping_moments
    union all
    select least(frame + getvariable('ping_frames'), getvariable('end_frame'))::integer as frame,
        false as is_snapshot, false as is_moment
    from ping_moments
)
select frame, bool_or(is_snapshot) as is_snapshot, bool_or(is_moment) as is_moment
from raw
group by frame;

-- Each army and economy unit at each check frame.
create or replace temp table placed_units as
select check_frame.frame, check_frame.is_snapshot, check_frame.is_moment,
    life.unit_id, life.from_frame, life.ally_team, life.metal, life.is_army,
    placed_coordinate(position.frame, position.x, life.from_frame, life.created_x) as x,
    placed_coordinate(position.frame, position.z, life.from_frame, life.created_z) as z
from ping_check_frames as check_frame
join general_lives as life
    on (life.is_army or life.extractor or life.class in ('factory', 'builder'))
    and life.ally_team >= 0
    and life.available_frame <= check_frame.frame and life.until_frame > check_frame.frame
asof left join positions as position
    on position.unit_id = life.unit_id and position.frame <= check_frame.frame;

create or replace temp table side_army as
select frame, is_snapshot, ally_team, cell_of(x, z).cx as cx, cell_of(x, z).cz as cz,
    sum(metal) as metal
from placed_units
where is_army
group by all;

create or replace temp table side_army_here as
select frame, is_snapshot, ally_team, cx, cz, sum(metal) as metal
from ping_cells('side_army')
group by all;

-- Each cell where a side has a finished structure at a moment.
create or replace temp table side_structures as
select distinct moment.frame, life.ally_team, cell_of(life.created_x, life.created_z).cx as cx,
    cell_of(life.created_x, life.created_z).cz as cz
from (select distinct frame from ping_moments) as moment
join general_lives as life
    on not life.moves and life.ally_team >= 0
    and life.available_frame <= moment.frame and life.until_frame > moment.frame;

-- The enemy just lost army here, and what it has here stays worth at most
-- `weak_share` of the allied army here at the moment, every 5 s snapshot inside
-- the next minute, and the exact +60 s deadline. It also has a structure here to
-- attack: without one, an attack that broke on an allied base would count too.
create or replace temp table weak_cells as
with candidates as (
    select loss.ally_team, loss.frame, loss.cx, loss.cz,
        least(loss.frame + getvariable('ping_frames'), getvariable('end_frame'))::integer
            as deadline
    from losses_here as loss
    semi join ping_cells('side_structures') as structure
        on structure.frame = loss.frame and structure.ally_team <> loss.ally_team
        and structure.cx = loss.cx and structure.cz = loss.cz
    where loss.enemy_army_before >= getvariable('ping_metal')
),
standing as (
    select candidate.ally_team, candidate.frame, candidate.cx, candidate.cz, army.frame as at_frame,
        coalesce(sum(army.metal) filter (army.ally_team <> candidate.ally_team), 0) as enemy,
        coalesce(sum(army.metal) filter (army.ally_team = candidate.ally_team), 0) as allied
    from candidates as candidate
    left join side_army_here as army
        on army.cx = candidate.cx and army.cz = candidate.cz
        and (
            army.frame = candidate.frame
            or army.frame = candidate.deadline
            or (army.is_snapshot and army.frame > candidate.frame and army.frame < candidate.deadline)
        )
    group by all
)

select ally_team, frame, cx, cz
from standing
group by all
having bool_and(enemy <= getvariable('weak_share') * allied);

-- Army units standing within `ping_reach` of an enemy extractor, factory or
-- builder at each check frame.
create or replace temp table army_near_economy as
with economy as (
    -- a square of `ping_reach` a side and those around it hold everything within reach
    select frame, ally_team, x, z, floor(x / getvariable('ping_reach'))::integer + dx.step as sx,
        floor(z / getvariable('ping_reach'))::integer + dz.step as sz
    from placed_units
    cross join (values (-1), (0), (1)) as dx(step)
    cross join (values (-1), (0), (1)) as dz(step)
    where not is_army
)

select distinct army.unit_id, army.from_frame, army.frame, army.is_snapshot
from placed_units as army
join economy
    on economy.frame = army.frame and economy.ally_team <> army.ally_team
    and economy.sx = floor(army.x / getvariable('ping_reach'))::integer
    and economy.sz = floor(army.z / getvariable('ping_reach'))::integer
where army.is_army
    and pow(economy.x - army.x, 2) + pow(economy.z - army.z, 2)
        <= pow(getvariable('ping_reach'), 2);

-- Army at each decision frame that is not near the other side's economy now,
-- and comes within reach at any 5 s snapshot in `(frame, frame + ping_frames]`
-- or at the exact deadline `least(frame + ping_frames, end_frame)`.
create or replace temp table coming_army as
with moment_army as (
    select army.frame, army.unit_id, army.from_frame, army.ally_team, army.metal, army.x, army.z,
        least(army.frame + getvariable('ping_frames'), getvariable('end_frame'))::integer
            as deadline
    from placed_units as army
    left join army_near_economy as near
        on near.unit_id = army.unit_id and near.from_frame = army.from_frame
        and near.frame = army.frame
    where army.is_army and army.is_moment and near.frame is null
)

select army.frame, army.ally_team, cell_of(army.x, army.z).cx as cx,
    cell_of(army.x, army.z).cz as cz, sum(army.metal) as metal
from moment_army as army
where exists (
    select 1 from army_near_economy as future
    where future.unit_id = army.unit_id and future.from_frame = army.from_frame
        and future.frame > army.frame
        and (
            (future.is_snapshot and future.frame <= army.deadline)
            or future.frame = army.deadline
        )
)
group by all;

create or replace temp table ping_targets as
select 'need_help' as name, ally_team, frame, cx, cz
from losses_here
where own_after >= getvariable('ping_metal') and own_after >= 2 * enemy_after
union all
select 'enemy_weak', ally_team, frame, cx, cz
from weak_cells
union all
select 'enemy_coming', moment.ally_team, moment.frame, army.cx, army.cz
from ping_moments as moment
join ping_cells('coming_army') as army
    on army.frame = moment.frame and army.ally_team <> moment.ally_team
group by all
having sum(army.metal) >= getvariable('ping_metal');
