-- What each block gave each player, from the block's start to `after_frames` after its
-- end (the judged frame), as the change of a lead over the enemy side in the player's
-- lane, so that what the team had before the block is not counted.

-- The frames things standing are counted at: both ends of every block, and the minutes
-- the economy is judged at (`economy_frames`).
create or replace temp table counted_frames as
select from_frame as frame from blocks
union
select judged_frame from blocks
union
select frame from unnest(getvariable('economy_frames')) as judged(frame)
where frame <= getvariable('last_frame');

create or replace temp table standing_at as
select counted.frame, unit.*
from counted_frames as counted
join standing as unit on unit.from_frame <= counted.frame and unit.until_frame > counted.frame;

-- A side's finished extractors and whether it holds the cell, per counted frame and
-- cell. A side holds a cell when it has finished structures there and the enemy none.
create or replace temp table side_cells as
with structures as (
    select frame, ally_team, cell_of(x, z) as cell,
        count(*) filter (where extractor) as extractors,
        count(*) as structures
    from standing_at
    where static
    group by all
)

select
    own.frame,
    own.ally_team,
    own.cell,
    own.extractors,
    enemy.structures is null as held
from structures as own
left join structures as enemy
    on enemy.frame = own.frame and enemy.cell = own.cell and enemy.ally_team <> own.ally_team;

-- The lead in a player's lane at both ends of the block: its side's extractors and
-- held cells less the enemy's, in the lane (`lane`) and in its home lane alone (`home`).
create or replace temp table lane_leads as
with both_lanes as (
    select 'lane' as lane, block, team, cell from lanes
    union all
    select 'home', block.block, home.team, home.cell
    from blocks as block
    cross join home_lanes as home
)

select
    lane.lane,
    lane.block,
    lane.team,
    point.name as point,
    sum(if(side.ally_team = player.ally_team, side.extractors, -side.extractors))::integer
        as extractors,
    coalesce(sum(if(side.ally_team = player.ally_team, 1, -1)) filter (where side.held), 0)::integer
        as held
from both_lanes as lane
join starts as player using (team)
join blocks as block using (block)
cross join (values ('start'), ('end')) as point(name)
join side_cells as side
    on side.cell = lane.cell
    and side.frame = if(point.name = 'start', block.from_frame, block.judged_frame)
group by all;

-- Metal of finished units destroyed in the player's lane while the block was judged:
-- the enemy's, and its own side's. Units their own side reclaimed are not counted.
create or replace temp table lane_exchange as
select
    lane.block,
    lane.team,
    coalesce(sum(death.metal) filter (where death.ally_team <> player.ally_team), 0) as destroyed,
    coalesce(sum(death.metal) filter (where death.ally_team = player.ally_team), 0) as lost
from lanes as lane
join starts as player using (team)
join blocks as block using (block)
join deaths as death
    on cell_of(death.x, death.z) = lane.cell
    and death.frame >= block.from_frame and death.frame < block.judged_frame
    and not death.reclaimed
group by all;

-- Commanders destroyed anywhere while the block was judged.
create or replace temp table block_commanders as
select
    block.block,
    player.team,
    count(*) filter (where death.ally_team <> player.ally_team) as commanders_killed,
    count(*) filter (where death.ally_team = player.ally_team) as commanders_lost
from blocks as block
cross join starts as player
join deaths as death
    on death.class = 'commander'
    and death.frame >= block.from_frame and death.frame < block.judged_frame
    and not death.reclaimed
group by all;

-- Built metal: the metal cost of a player's finished units standing, as the evaluation's
-- economy measures count it, with its side's and the enemy side's.
create or replace temp table built as
with own as (
    select frame, team, ally_team, sum(metal) as metal
    from standing_at
    group by all
)

select
    counted.frame,
    player.team,
    coalesce(max(own.metal) filter (where own.team = player.team), 0) as metal,
    coalesce(sum(own.metal) filter (where own.ally_team = player.ally_team), 0) as side_metal,
    coalesce(sum(own.metal) filter (where own.ally_team <> player.ally_team), 0) as enemy_metal
from counted_frames as counted
cross join starts as player
left join own on own.frame = counted.frame
group by all;

-- How far forward the player's army stood in the block: the share of its army's metal
-- past `enemy_half` of the way to the enemy, over the block's snapshots.
create or replace temp table block_forward as
select
    army.block,
    army.team,
    sum(army.metal) filter (where front.front > getvariable('enemy_half')) / sum(army.metal)
        as forward_share,
    sum(army.metal) / count(distinct army.frame) as army_metal
from block_army as army
join cell_fronts as front using (team, cell)
group by all;

create or replace temp table player_blocks as
select
    block.block,
    block.from_frame,
    player.team,
    player.ally_team,
    coalesce(after.extractors, 0) - coalesce(before.extractors, 0) as extractors_change,
    coalesce(before.extractors, 0) as extractors_lead,
    coalesce(home_after.extractors, 0) - coalesce(home_before.extractors, 0)
        as home_extractors_change,
    coalesce(exchange.destroyed, 0) as destroyed_metal,
    coalesce(exchange.lost, 0) as lost_metal,
    coalesce(exchange.destroyed, 0) - coalesce(exchange.lost, 0) as exchange_metal,
    coalesce(after.held, 0) - coalesce(before.held, 0) as held_change,
    coalesce(commanders.commanders_killed, 0) as commanders_killed,
    coalesce(commanders.commanders_lost, 0) as commanders_lost,
    built_after.metal - built_before.metal as built_change,
    built_after.side_metal - built_before.side_metal as side_built_change,
    forward.forward_share,
    coalesce(forward.army_metal, 0) as army_metal,
    (select count(*) from lanes as lane where lane.block = block.block and lane.team = player.team)
        as lane_cells
from blocks as block
cross join starts as player
left join lane_leads as before
    on before.lane = 'lane' and before.block = block.block and before.team = player.team
    and before.point = 'start'
left join lane_leads as after
    on after.lane = 'lane' and after.block = block.block and after.team = player.team
    and after.point = 'end'
left join lane_leads as home_before
    on home_before.lane = 'home' and home_before.block = block.block
    and home_before.team = player.team and home_before.point = 'start'
left join lane_leads as home_after
    on home_after.lane = 'home' and home_after.block = block.block
    and home_after.team = player.team and home_after.point = 'end'
left join lane_exchange as exchange on exchange.block = block.block and exchange.team = player.team
left join block_commanders as commanders
    on commanders.block = block.block and commanders.team = player.team
join built as built_before on built_before.frame = block.from_frame and built_before.team = player.team
join built as built_after on built_after.frame = block.judged_frame and built_after.team = player.team
left join block_forward as forward on forward.block = block.block and forward.team = player.team
order by player.team, block.block;

-- Each player's built metal, its side's and the enemy side's at the minutes the economy
-- is judged at.
create or replace temp table player_economy as
select frame as judged_frame, team, metal as built_metal, side_metal, enemy_metal
from built
where frame in (select unnest(getvariable('economy_frames')))
order by team, frame;
