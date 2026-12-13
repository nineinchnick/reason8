-- One headless game's state export: the units standing, the mobile units' places and
-- the deaths, with what each unit counts as (`kinds`: class, metal, extractor, army,
-- static), the players and their starts. The full state is read, what no team saw
-- too: these tables give the reward, which never becomes an input.

-- The life events in the export's order, each with the life of its unit id it belongs
-- to and whether that life was finished before it.
create or replace temp table life_events as
with ordered as (
    select file_row_number as row_order, frame, kind, unit_id, unit_def, team, from_team, x, z,
        reclaimed
    from read_parquet(getvariable('events_file'), file_row_number = true)
    where kind in ('created', 'finished', 'given', 'destroyed')
),

numbered as (
    select *,
        count(*) filter (where kind = 'created')
            over (partition by unit_id order by row_order rows unbounded preceding) as life
    from ordered
)

select *,
    coalesce(
        count(*) filter (where kind = 'finished') over (
            partition by unit_id, life order by row_order
            rows between unbounded preceding and 1 preceding
        ) > 0,
        false
    ) as finished_before
from numbered;

-- Stretches a finished unit stood with one owner: from its finishing, or its being given
-- once finished, until it was given away or destroyed. Structures do not move: their
-- place is where the stretch began.
create or replace temp table standing as
with stretches as (
    select *,
        lead(frame) over (partition by unit_id, life order by row_order) as next_frame
    from life_events
    where kind = 'finished' or (kind in ('given', 'destroyed') and finished_before)
)

select
    stretch.unit_id,
    stretch.team,
    player.ally_team,
    stretch.frame as from_frame,
    coalesce(stretch.next_frame, 2147483647) as until_frame,
    stretch.x::double as x,
    stretch.z::double as z,
    kind.class,
    kind.metal,
    kind.extractor,
    kind.static
from stretches as stretch
join players as player using (team)
join kinds as kind using (unit_def)
where stretch.kind in ('finished', 'given');

-- Destroyed units that had been finished, with their owner then, where they died and
-- whether their own side reclaimed them.
create or replace temp table deaths as
select
    death.frame,
    death.unit_id,
    death.team,
    player.ally_team,
    death.x::double as x,
    death.z::double as z,
    coalesce(death.reclaimed, false) as reclaimed,
    kind.class,
    kind.metal
from life_events as death
join players as player using (team)
join kinds as kind using (unit_def)
where death.kind = 'destroyed' and death.finished_before;

-- Finished mobile units at every snapshot (the export's `units` has those that can move).
create or replace temp table snapshots as
select
    unit.frame,
    unit.unit_id,
    unit.team,
    player.ally_team,
    unit.x::double as x,
    unit.z::double as z,
    kind.class,
    kind.metal,
    kind.is_army
from read_parquet(getvariable('units_file')) as unit
join players as player using (team)
join kinds as kind using (unit_def)
where unit.build_pct >= 100 and not kind.static;

-- Each player's start: where its commander stood in the first snapshot that has it.
create or replace temp table starts as
select team, ally_team, arg_min(x, frame) as x, arg_min(z, frame) as z
from snapshots
where class = 'commander'
group by team, ally_team;
