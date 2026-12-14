-- One row per player who, before the end of the window, was given army by a teammate
-- who had stopped (or was about to: `donor_stop_lead_frames` before the stop), from the
-- re-simulated transfers. Reads the views `given` (replay, frame, unit_id, unit_def,
-- team, from_team), `unit_classes` (unit_def, class, metal) and the table
-- `player_signals`, and the variables set by `reason8.openings.clean`.
create or replace temp table takeovers as
with transfers as (
    select
        given.replay,
        given.team as team_id,
        given.frame,
        unit_class.metal,
        unit_class.class in (select unnest(getvariable('army_classes'))) as is_army,
        receiver.ally_team_id = donor.ally_team_id as same_ally,
        coalesce(given.frame >= donor.stop_frame - getvariable('donor_stop_lead_frames'), false) as donor_gone
    from given
    join player_signals as receiver on receiver.replay = given.replay and receiver.team_id = given.team
    join player_signals as donor on donor.replay = given.replay and donor.team_id = given.from_team
    left join unit_classes as unit_class using (unit_def)
    where given.frame < getvariable('window_frames')
)
select replay, team_id, sum(metal) as army_metal_from_stopped
from transfers
where is_army and same_ally and donor_gone
group by all
having sum(metal) >= getvariable('takeover_metal');
