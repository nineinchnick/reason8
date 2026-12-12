-- Only observations before the last possible decision can affect the inputs.
create or replace temp table units as
select unit_id, team, unit_def, from_frame, until_frame, finished_frame, moves, x, z
from read_parquet(getvariable('units_file'))
where match_id = getvariable('game') and from_frame < getvariable('end_frame');

create or replace temp table positions as
select unit_id, frame, x, z, health_pct
from read_parquet(getvariable('positions_file'))
where match_id = getvariable('game') and frame < getvariable('end_frame');
