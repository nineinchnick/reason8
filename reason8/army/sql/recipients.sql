-- A request is a replay packet or a complete gesture in one game. Match
-- the unit's most recent life first. Filtering by team or type before this
-- lookup can assign a recycled ID to its previous owner.
create or replace temp table recipients as
with requested as (
    select
        seq,
        team,
        greatest(frame - 1, 0) as state_frame,
        unnest(targets) as unit_id
    from requests
), owned as (
    select request.seq, request.unit_id, life.unit_def, life.from_frame
    from requested as request
    asof join units as life
        on request.unit_id = life.unit_id and request.state_frame >= life.from_frame
    where life.team = request.team
        and (life.until_frame is null or request.state_frame < life.until_frame)
)
select distinct seq, unit_id, from_frame
from owned
semi join types using (unit_def);
