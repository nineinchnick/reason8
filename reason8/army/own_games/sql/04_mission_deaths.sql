-- Every unit destroyed by the enemy that counts in a scored mission's fight, once per
-- mission, from ``missions``, ``scored_statuses``, ``mission_units`` (the units sent),
-- ``ownership``, ``teams``, ``deaths`` (``01_death_chains.sql``) and ``extractor_income``.
--
-- ``mission_windows``: a mission's deaths are those after its start (a death at the frame of
-- the draw belongs to the mission before) until `tail_frames` after its end, or until the
-- team's next mission starts when that is sooner, so that no death of a team counts in two
-- of its missions. Teammates' missions may share deaths: each is its own example.
-- ``mission_sends``: each unit sent, while the player who sent it owns it in the life it
-- was sent in (``ownership``): an id the engine gives a new unit, or a unit given away or
-- captured, is no longer the unit sent.
-- ``mission_deaths``: a death counts when the unit was destroyed within `around` of the
-- target, when it was a unit sent, when a unit sent destroyed it, or when it was a
-- structure of the player. A unit sent destroyed it when it was the unit sent at the frame
-- it acted (``action_frame``): a shell or an explosion of a sent unit that has died since
-- still counts, and a unit that took its id since does not. ``lost`` is a unit of the player's side; ``killed`` an enemy unit
-- the side destroyed. A finished extractor counts for its metal and what it makes in
-- `extractor_frames` (``scored_metal``); any other unit, and an unfinished extractor, for
-- the metal built into it.
create or replace temp table mission_windows as
select
    mission.*,
    least(
        mission.end_frame + getvariable('tail_frames'),
        coalesce(
            lead(mission.start_frame) over (
                partition by mission.team order by mission.start_frame, mission.mission
            ),
            mission.end_frame + getvariable('tail_frames')
        )
    ) as window_end_frame
from missions as mission;

create or replace temp table mission_sends as
select
    unit.team,
    unit.mission,
    unit.unit_id,
    owner.life,
    owner.until_frame,
    min(unit.sent_frame) as sent_frame
from mission_units as unit
join ownership as owner
    on owner.unit_id = unit.unit_id
    and owner.team = unit.team
    and unit.sent_frame between owner.from_frame and owner.until_frame
group by all;

create or replace temp table mission_deaths as
with counted as (
    select
        mission.team,
        mission.mission,
        side.ally_team as side,
        death.frame,
        death.unit_id,
        death.unit_def,
        death.team as owner,
        death.attacker,
        death.extractor,
        death.finished,
        death.static,
        death.metal,
        death.value,
        death.ally <> side.ally_team and death.killer_ally = side.ally_team as killed,
        death.ally = side.ally_team as lost,
        (death.x - mission.target_x) ** 2 + (death.z - mission.target_z) ** 2
            <= getvariable('around') ** 2 as near_target,
        exists (
            select 1
            from mission_sends as sent
            where sent.team = mission.team
                and sent.mission = mission.mission
                and sent.unit_id = death.unit_id
                and death.frame between sent.sent_frame and sent.until_frame
        ) as of_sent,
        exists (
            select 1
            from mission_sends as sent
            where sent.team = mission.team
                and sent.mission = mission.mission
                and sent.unit_id = death.attacker
                and death.action_frame between sent.sent_frame and sent.until_frame
        ) as by_sent,
        death.team = mission.team and death.static as own_structure
    from mission_windows as mission
    join scored_statuses using (status)
    join teams as side on side.team = mission.team
    join deaths as death
        on death.frame > mission.start_frame
        and death.frame <= mission.window_end_frame
)
select
    counted.* exclude (killed, lost),
    killed and (near_target or by_sent) as killed,
    lost and (near_target or of_sent or own_structure) as lost,
    if(extractor and finished, coalesce(income.metal_per_second, 0), 0) as extractor_income,
    metal + if(extractor and finished, coalesce(income.metal_per_second, 0), 0)
        * getvariable('extractor_frames') / getvariable('frames_per_second') as scored_metal
from counted
left join extractor_income as income
    on income.unit_id = counted.unit_id
    and counted.frame between income.created_frame and income.end_frame
where (killed and (near_target or by_sent)) or (lost and (near_target or of_sent or own_structure));
