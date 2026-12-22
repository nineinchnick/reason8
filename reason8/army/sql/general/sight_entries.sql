create or replace temp table sight_entries as
select unit_id, ally_team, sense = 'los' as in_sight, frame, x, z
from visibility
where entered;
