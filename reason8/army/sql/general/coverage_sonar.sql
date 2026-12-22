-- Near the ground the radar grid also gives sonar. Older grids lack this column.
create or replace temp table coverage_sonar as
select match_id, ally_team, frame, radar from coverage;
