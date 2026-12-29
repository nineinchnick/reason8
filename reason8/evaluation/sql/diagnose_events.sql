-- Load unit life events and unit static flags for 00_ownership.sql.
-- Inputs: variable `events_file`; temp table `unit_meta`.
create or replace temp table events as
select
    file_row_number as event_order,
    frame,
    kind::varchar as kind,
    unit_id,
    unit_def::varchar as unit_def,
    team,
    x,
    z,
    builder,
    by_team,
    weapon_def,
    coalesce(reclaimed, false) as reclaimed
from read_parquet(getvariable('events_file'), file_row_number = true)
where kind in ('created', 'finished', 'given', 'destroyed');

create or replace temp table unit_kinds as
select
    unit_def,
    is_static as static
from unit_meta;
