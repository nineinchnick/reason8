-- What the player answered at each moment, from its group orders (`queue_ends`): whether
-- it gave the army new orders in the step before the moment, where it had sent each unit,
-- and its main target. Runs after `KNOWLEDGE_FILES`.
--
-- A unit's destination is the last place in its queue while the unit is more than
-- `arrived_distance` from it, else where the unit stands: a unit the player holds there.
-- A unit is sent anew when the last place of its queue moves by more than
-- `sent_distance` in the `step_frames` up to the moment, by an order of the player: a
-- command the replay holds to the unit (`commanded`) at most `command_frames` before the
-- change, or its factory's order in the `factory_frames` after it was finished.

create or replace temp table answer_units as
select
    moment.team,
    moment.frame,
    life.unit_id,
    life.is_scout,
    life.class,
    life.metal,
    placed_coordinate(position.frame, position.x, life.from_frame, life.created_x) as x,
    placed_coordinate(position.frame, position.z, life.from_frame, life.created_z) as z,
    if(queue.frame >= life.from_frame, queue.end_x, null) as end_x,
    if(queue.frame >= life.from_frame, queue.end_z, null) as end_z
from moments as moment
join general_lives as life
    on life.team = moment.team and (life.is_army or life.is_scout)
    and life.available_frame <= moment.frame and life.until_frame > moment.frame
asof left join positions as position
    on position.unit_id = life.unit_id and position.frame <= moment.frame
asof left join queue_ends as queue
    on queue.unit_id = life.unit_id and queue.frame <= moment.frame;

create or replace temp table answer_destinations as
select
    *,
    end_x is not null
        and sqrt((end_x - x) ^ 2 + (end_z - z) ^ 2) > getvariable('arrived_distance') as moving,
    if(moving, end_x, x) as destination_x,
    if(moving, end_z, z) as destination_z
from answer_units;

-- The frames at which a unit's queue sent it somewhere new.
create or replace temp table answer_sends as
with changes as (
    select
        unit_id,
        frame,
        end_x,
        end_z,
        lag(end_x) over by_unit as before_x,
        lag(end_z) over by_unit as before_z
    from queue_ends
    window by_unit as (partition by unit_id order by frame)
)

select unit_id, frame
from changes as change
where end_x is not null
    and (before_x is null
        or sqrt((end_x - before_x) ^ 2 + (end_z - before_z) ^ 2) > getvariable('sent_distance'))
    and (
        exists (
            select 1
            from read_parquet(getvariable('commanded_file')) as command
            where command.match_id = getvariable('game') and command.unit_id = change.unit_id
                and command.frame between change.frame - getvariable('command_frames')
                    and change.frame
        )
        -- the factory's order reaches only the life it made: a transfer keeps the
        -- finish frame for the new owner, and a unit id can come back for a later unit
        or exists (
            select 1
            from general_lives as life
            where life.unit_id = change.unit_id
                and life.from_frame <= life.finished_frame
                and change.frame >= life.from_frame
                and change.frame < life.until_frame
                and change.frame between life.finished_frame
                    and life.finished_frame::bigint + getvariable('factory_frames')
        )
    );

-- Each class's metal per cell where the player had sent it.
create or replace temp table moment_destinations as
select
    team,
    frame,
    is_scout,
    class,
    cell_of(destination_x, destination_z) as cell,
    sum(metal)::float as metal
from answer_destinations
group by all;

-- The main target: the block of 3 x 3 cells holding the most of the army's destinations
-- (on equal metal the block whose middle has the lower row, then the lower column), at the
-- metal-weighted centre of the destinations in it. The second plan is the heaviest block
-- that shares no cell with the first.
create or replace temp table answer_blocks as
with cells as (
    select team, frame, cell.cx as cx, cell.cz as cz, sum(metal) as metal
    from moment_destinations
    where not is_scout
    group by all
),
middles as (
    select distinct team, frame, cx + step_x as cx, cz + step_z as cz
    from cells
    cross join (select unnest([-1, 0, 1]) as step_x)
    cross join (select unnest([-1, 0, 1]) as step_z)
    where cx + step_x between 0 and getvariable('columns') - 1
        and cz + step_z between 0 and getvariable('rows') - 1
)

select middle.team, middle.frame, middle.cx, middle.cz, sum(cell.metal) as metal
from middles as middle
join cells as cell
    on cell.team = middle.team and cell.frame = middle.frame
    and abs(cell.cx - middle.cx) <= 1 and abs(cell.cz - middle.cz) <= 1
group by all;

create or replace temp table moment_answers as
with army as (
    select
        team,
        frame,
        sum(metal) as metal,
        coalesce(sum(metal) filter (sent.unit_id is not null), 0) as sent_metal
    from answer_destinations as unit
    left join (
        -- only the team's own orders: a unit sent by its previous owner in the step is not
        select distinct moment.team, moment.frame, send.unit_id
        from moments as moment
        join answer_sends as send
            on send.frame > moment.frame - getvariable('step_frames') and send.frame <= moment.frame
        join general_lives as life
            on life.unit_id = send.unit_id and life.team = moment.team
            and life.from_frame <= send.frame and life.until_frame > send.frame
    ) as sent using (team, frame, unit_id)
    where not unit.is_scout
    group by all
),
first as (
    select team, frame, arg_max(struct_pack(cx := cx, cz := cz), (metal, -cz, -cx)) as cell,
        max(metal) as metal
    from answer_blocks
    group by all
),
second as (
    select block.team, block.frame,
        arg_max(struct_pack(cx := block.cx, cz := block.cz), (block.metal, -block.cz, -block.cx)) as cell,
        max(block.metal) as metal
    from answer_blocks as block
    join first using (team, frame)
    where greatest(abs(block.cx - first.cell.cx), abs(block.cz - first.cell.cz)) >= 3
    group by all
),
centres as (
    select
        unit.team,
        unit.frame,
        plan.rank,
        sum(unit.metal * unit.destination_x) / sum(unit.metal) as x,
        sum(unit.metal * unit.destination_z) / sum(unit.metal) as z
    from answer_destinations as unit
    join (
        select team, frame, 1 as rank, cell from first
        union all
        select team, frame, 2, cell from second
    ) as plan using (team, frame)
    where not unit.is_scout
        and abs(cell_of(unit.destination_x, unit.destination_z).cx - plan.cell.cx) <= 1
        and abs(cell_of(unit.destination_x, unit.destination_z).cz - plan.cell.cz) <= 1
    group by all
)

select
    army.team,
    army.frame,
    army.metal::float as army_metal,
    (army.sent_metal / army.metal)::float as sent_share,
    main.x::float as plan_x,
    main.z::float as plan_z,
    cell_of(main.x, main.z).cx as plan_cx,
    cell_of(main.x, main.z).cz as plan_cz,
    (first.metal / army.metal)::float as plan_share,
    cell_of(other.x, other.z).cx as second_cx,
    cell_of(other.x, other.z).cz as second_cz,
    coalesce(second.metal / army.metal, 0)::float as second_share
from army
join first using (team, frame)
join centres as main on main.team = army.team and main.frame = army.frame and main.rank = 1
left join second using (team, frame)
left join centres as other on other.team = army.team and other.frame = army.frame and other.rank = 2
where army.metal > 0;
