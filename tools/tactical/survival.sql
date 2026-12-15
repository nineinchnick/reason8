-- The state export labels a frame one before the native controller.
-- Keep follow-up independent of repair, re-entry and subsequent retreats.
with cohort as (
    select unit_id,
           min(frame) filter (kind = 'start') as first_order,
           min(frame + 1) filter (kind = 'death') as death_frame
    from events
    group by unit_id
    having bool_or(kind = 'exposed')
)
select count(*) as exposed,
       count(*) filter (death_frame is null or death_frame > 1350) as standing,
       count(*) filter (first_order <= 750) as followed,
       count(*) filter (first_order > 750) as late,
       count(*) filter (first_order <= 750 and
           (death_frame is null or death_frame > first_order + 600)) as survived
from cohort
