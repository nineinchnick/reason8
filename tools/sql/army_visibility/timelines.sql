-- Only sight and position samples before the decision horizon can contribute.
create or replace temp table units as
select *, row_number() over () as unit_order
from read_parquet(getvariable('units_file'))
where match_id = getvariable('game') and from_frame < getvariable('end_frame');

create or replace temp table sight as
select * from read_parquet(getvariable('sight_file'))
where match_id = getvariable('game') and from_frame < getvariable('end_frame')
    and sense = 'los';

create or replace temp table positions as
select unit_id, frame, x, z from read_parquet(getvariable('positions_file'))
where match_id = getvariable('game') and frame < getvariable('end_frame');
