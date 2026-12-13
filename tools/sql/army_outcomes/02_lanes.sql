-- The general's cells (`cell` map units a side), each with the way to the enemy of
-- every player: its distance to the nearest start of the player's side over that plus
-- the distance to the nearest enemy start, 0 at home and 1 at an enemy start, as the
-- general's `front` input counts it.
create or replace temp macro cell_of(x, z) as
    least(greatest(floor(z / getvariable('cell'))::integer, 0), getvariable('rows') - 1)
        * getvariable('columns')
    + least(greatest(floor(x / getvariable('cell'))::integer, 0), getvariable('columns') - 1);

create or replace temp table cells as
select
    cz * getvariable('columns') + cx as cell,
    cx,
    cz,
    (cx + 0.5) * getvariable('cell') as x,
    (cz + 0.5) * getvariable('cell') as z
from range(getvariable('columns')) as columns(cx), range(getvariable('rows')) as rows(cz);

create or replace temp table cell_fronts as
select
    player.team,
    cell.cell,
    min(sqrt((cell.x - start.x) ^ 2 + (cell.z - start.z) ^ 2))
        filter (where start.ally_team = player.ally_team) as to_own,
    min(sqrt((cell.x - start.x) ^ 2 + (cell.z - start.z) ^ 2))
        filter (where start.ally_team <> player.ally_team) as to_enemy,
    to_own / greatest(to_own + to_enemy, 1) as front
from starts as player
cross join cells as cell
cross join starts as start
group by player.team, cell.cell;

-- The cells nearer a player's start than any teammate's: its own part of the base.
create or replace temp table home_lanes as
select player.team, cell.cell
from starts as player
cross join cells as cell
join starts as teammate on teammate.ally_team = player.ally_team
group by player.team, cell.cell, player.x, player.z, cell.x, cell.z
having sqrt((cell.x - player.x) ^ 2 + (cell.z - player.z) ^ 2)
    <= min(sqrt((cell.x - teammate.x) ^ 2 + (cell.z - teammate.z) ^ 2));

-- Teammates whose home lanes touch: the lanes where a player's push spills over.
create or replace temp table neighbours as
select distinct own.team, other.team as neighbour
from home_lanes as own
join cells as own_cell on own_cell.cell = own.cell
join starts as own_start on own_start.team = own.team
join starts as other_start
    on other_start.ally_team = own_start.ally_team and other_start.team <> own.team
join home_lanes as other on other.team = other_start.team
join cells as other_cell on other_cell.cell = other.cell
where abs(own_cell.cx - other_cell.cx) + abs(own_cell.cz - other_cell.cz) = 1;

-- The blocks a player's tilt is drawn for: `block_frames` long from `first_block_frame`,
-- each judged until `after_frames` after it ends, while that is before the game ended
-- and the block ends by `last_block_end_frame`.
create or replace temp table blocks as
select
    block,
    getvariable('first_block_frame') + block * getvariable('block_frames') as from_frame,
    from_frame + getvariable('block_frames') as until_frame,
    until_frame + getvariable('after_frames') as judged_frame
from range(100) as blocks(block)
where until_frame <= getvariable('last_block_end_frame')
    and until_frame + getvariable('after_frames') <= getvariable('last_frame');

-- The player's army (army classes, scouts left out) at each snapshot of a block.
create or replace temp table block_army as
select
    block.block,
    unit.team,
    unit.frame,
    cell_of(unit.x, unit.z) as cell,
    sum(unit.metal) as metal
from blocks as block
join snapshots as unit
    on unit.frame >= block.from_frame and unit.frame < block.until_frame
where unit.is_army
group by all;

-- A player's lane in a block: its home lane, and the cells where it kept at least
-- `army_cell_share` of its army's metal at some snapshot of the block.
create or replace temp table lanes as
select block.block, lane.team, lane.cell
from blocks as block
cross join home_lanes as lane
union
select block, team, cell
from (
    select block, team, frame, cell, metal / sum(metal) over (partition by block, team, frame) as share
    from block_army
)
where share >= getvariable('army_cell_share');
