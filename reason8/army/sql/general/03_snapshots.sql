-- The player's army metal in each cell every `snapshot_frames`, to find the moments its
-- units arrive somewhere. Only finished army units count; `settled` is the metal of those
-- finished `arrival_frames` before, so that units leaving their factory do not arrive.
create or replace temp table snapshot_frames as
select unnest(generate_series(0, getvariable('end_frame'), getvariable('snapshot_frames')))::integer
    as frame;

create or replace temp table army_snapshots as
with placed as (
    select
        snapshot.frame,
        life.team,
        life.metal,
        life.available_frame <= snapshot.frame - getvariable('arrival_frames') as settled,
        cell_of(
            placed_coordinate(position.frame, position.x, life.from_frame, life.created_x),
            placed_coordinate(position.frame, position.z, life.from_frame, life.created_z)
        ) as cell
    from snapshot_frames as snapshot
    join general_lives as life
        on life.is_army and life.available_frame <= snapshot.frame
        and life.until_frame > snapshot.frame
    asof left join positions as position
        on position.unit_id = life.unit_id and position.frame <= snapshot.frame
)

select
    frame,
    team,
    cell.cx,
    cell.cz,
    sum(metal) as metal,
    coalesce(sum(metal) filter (settled), 0) as settled_metal,
    sum(sum(metal)) over (partition by frame, team) as total
from placed
group by frame, team, cell.cx, cell.cz;

-- An arrival: a cell gains at least `arrival_share` of the army's metal (and
-- `arrival_metal`) within `arrival_frames`, at the first snapshot it does.
create or replace temp table arrivals as
with gains as (
    select
        now.frame,
        now.team,
        now.cx,
        now.cz,
        now.settled_metal - coalesce(before.metal, 0) as gain,
        now.total
    from army_snapshots as now
    left join army_snapshots as before
        on before.team = now.team and before.cx = now.cx and before.cz = now.cz
        and before.frame = now.frame - getvariable('arrival_frames')
),
flagged as (
    select
        *,
        gain >= greatest(getvariable('arrival_metal'), getvariable('arrival_share') * total)
            as arrived
    from gains
),
runs as (
    select
        *,
        coalesce(
            lag(arrived) over cell_history
                and lag(frame) over cell_history = frame - getvariable('snapshot_frames'),
            false
        ) as arrived_before
    from flagged
    window cell_history as (partition by team, cx, cz order by frame)
)

select frame, team, (cx + 0.5) * getvariable('cell') as x, (cz + 0.5) * getvariable('cell') as z
from runs
where arrived and not arrived_before;
