-- One game's rows of the policy table's timelines and the army table, with the
-- order of the units table that `lives.sql` lists units in.
create or replace temp table units as
select *, file_row_number as unit_order
from read_parquet(getvariable('units_file'), file_row_number = true)
where match_id = getvariable('game');

create or replace temp table positions as
select match_id, unit_id, frame, x, z, health_pct
from read_parquet(getvariable('positions_file'))
where match_id = getvariable('game') and frame <= getvariable('end_frame');

create or replace temp table sight as
select *
from read_parquet(getvariable('sight_file'))
where match_id = getvariable('game');

create or replace temp table teams as
select match_id, team, ally_team, map_x, map_z
from read_parquet(getvariable('teams_file'))
where match_id = getvariable('game');

create or replace temp table threats as
select player_slot as team, frame, kind, x, z, enemy_metal
from read_parquet(getvariable('threats_file'))
where match_id = getvariable('game');

create or replace temp table hurt as
select team, frame, unit_id, x, z, how, class, metal, moves
from read_parquet(getvariable('hurt_file'))
where match_id = getvariable('game');

-- Moments are not known yet: `lives.sql` needs the table, and runs again once they are.
create or replace temp table game_moments (match_id bigint, state_frame integer, team integer);
