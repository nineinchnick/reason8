-- The moments the live general decided at (`live_moments`: team, frame, tick, kinds)
-- in place of those `05_moments.sql` of `tools/sql/army_general` makes, for the
-- queries that read the moments after it. Its army and kept moments as there, except
-- that a moment needs no game after it: the inputs do not look ahead.
create or replace temp table candidate_moments as
select team, frame, tick, kinds from live_moments;

create or replace temp table moment_army as
select moment.team, moment.frame, sum(life.metal) as metal, count(*) as units
from candidate_moments as moment
join general_lives as life
    on life.team = moment.team and life.is_army
    and life.finished_frame <= moment.frame and life.until_frame > moment.frame
group by all;

create or replace temp table game_moments as
select getvariable('game')::bigint as match_id, moment.frame as state_frame, moment.team
from candidate_moments as moment
semi join moment_army using (team, frame);
