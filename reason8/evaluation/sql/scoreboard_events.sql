create temp table events as
select file_row_number as event_order, frame, kind, unit_id, unit_def, team, x, z, reclaimed
from read_parquet(getvariable('events_file'), file_row_number = true)
where kind in ('created', 'finished', 'given', 'destroyed');

create temp table unit_kinds as
select *, class in ('raider', 'assault', 'artillery', 'antiair', 'naval') as army,
    not static and tech >= 3 and bucket in ('army', 'air', 'sea', 'strategic') as t3_army
from types;

create temp table cuts as
select * from (values
    ('10', 10 * getvariable('minute')),
    ('20', 20 * getvariable('minute')),
    ('30', 30 * getvariable('minute')),
    ('end', getvariable('last_frame'))
) as times(period, cutoff)
where cutoff <= getvariable('last_frame');
