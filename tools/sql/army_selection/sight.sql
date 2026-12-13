-- Only direct sightings can give precise locations. Read one match at a
-- time, with the same visibility and ownership intervals as the team views.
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

create or replace temp table game_moments as
select distinct match_id, player_slot as team, frame::integer - 1 as state_frame
from candidates;
