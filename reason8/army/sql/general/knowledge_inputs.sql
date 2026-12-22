create or replace temp table places as
select * from read_parquet(getvariable('places_file'))
where match_id = getvariable('game') and frame <= getvariable('end_frame');

create or replace temp table coverage as
select * from read_parquet(getvariable('coverage_file'))
where match_id = getvariable('game') and frame <= getvariable('end_frame');

create or replace temp table features as
select * exclude (file_row_number), file_row_number as feature_order
from read_parquet(getvariable('features_file'), file_row_number = true)
where match_id = getvariable('game');

create or replace temp table reclaim as
select * exclude (file_row_number), file_row_number as reclaim_order
from read_parquet(getvariable('reclaim_file'), file_row_number = true)
where match_id = getvariable('game');

create or replace temp table submerged_structures as
select match_id, unit_id, from_frame from submerged;

create or replace temp table resources as
select frame, team, metal_income, energy_income
from source_resources
where frame <= getvariable('end_frame');
