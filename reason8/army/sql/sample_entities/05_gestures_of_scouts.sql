-- The gestures whose units are all scouts, of those that are in the own army at the
-- moment: such a gesture scouts and is no answer to a threat.
create or replace temp table gestures_of_scouts as
with gesture_units as (
    select
        match_id,
        team,
        moment_index,
        position,
        unnest(unit_ids) as unit_id
    from moment_answers
)

select
    gesture.match_id,
    gesture.team,
    gesture.moment_index,
    gesture.position
from gesture_units as gesture
join moment_places as moment
    on moment.match_id = gesture.match_id
    and moment.team = gesture.team
    and moment.moment_index = gesture.moment_index
join view_army as unit
    on unit.match_id = gesture.match_id
    and unit.team = gesture.team
    and unit.frame = moment.frame
    and unit.unit_id = gesture.unit_id
group by all
having bool_and(unit.class = getvariable('scout_class'));
