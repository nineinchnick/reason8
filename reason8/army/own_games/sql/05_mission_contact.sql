-- The units sent to each scored mission and when the army first met the enemy there,
-- from ``mission_windows``, ``scored_statuses``, ``mission_sends``, ``lives``, ``ownership``,
-- ``unit_kinds``, ``teams``, ``first_hits`` (each unit's first hit by each enemy team,
-- with the place it was hit), ``damage`` (per damaged unit and attacker, summed over the
-- `damage_frames` up to the frame it is written at), ``structures``, ``snapshots`` and
-- ``positions``.
--
-- ``unit_places``: where every unit was, the snapshots and the mobile units' positions
-- between them; a structure stands where it was created for its whole life. A place
-- counts for a life only from the life's creation: a unit with an id the engine used
-- before has no place until its own first one.
-- ``mission_sent``: how many units were sent and their metal, in all and by the decision
-- that started the mission (``*_at_start``), and ``distance_at_send``, the median distance
-- of the units sent from the target when they were sent: what was left to walk, not what
-- was walked.
-- ``mission_hits``: the damage between a unit sent, while it was the unit sent and of the
-- team on the damage row, and a unit of a known enemy team, with the frame it happened at
-- and whether the unit hit was within `contact_reach` of the target. A first hit has its
-- frame and place. Summed damage happened at some frame of the interval it was summed
-- over that the unit hit was owned by the team the row names and the unit sent was the
-- one sent; it is put at the last such frame, so a fatal hit on a building counts though
-- the row is written after the building is gone, and a unit that took the id after the
-- victim died is not hit unless it belongs to the same team. Summed damage counts only
-- when the whole interval lies after the mission's start, so that damage from before the
-- draw does not. That is a deliberate, conservative exclusion: it also drops damage summed
-- over an interval that holds the start when the damage came after the draw, even to a
-- unit created after the draw, which cannot have been hit before it. What stays
-- uncertain: contact from summed damage can be up to `damage_frames` earlier than given,
-- and when two lives of one id on the same team overlap the interval, the newer is taken:
-- which of the two the summed damage hit cannot be told from it.
-- ``mission_contact``: the first of those hits until the mission's end at the target
-- (``contact_frame``) and anywhere (``first_hit_frame``). Damage whose attacker's team is
-- not known is no contact.
create or replace temp table unit_places as
select frame, unit_id, x, z from snapshots
union all
select frame, unit_id, x, z from positions;

create or replace temp table static_places as
select life.unit_id, life.created_frame, life.end_frame, life.x, life.z
from lives as life
join unit_kinds as kind using (unit_def)
where kind.static;

create or replace temp table mission_sent as
with placed as (
    select
        sent.*,
        mission.start_frame,
        coalesce(
            sqrt((fixed.x - mission.target_x) ** 2 + (fixed.z - mission.target_z) ** 2),
            if(
                place.frame >= life.created_frame,
                sqrt((place.x - mission.target_x) ** 2 + (place.z - mission.target_z) ** 2),
                null
            )
        ) as distance
    from mission_sends as sent
    join mission_windows as mission using (team, mission)
    join lives as life using (unit_id, life)
    left join static_places as fixed
        on fixed.unit_id = sent.unit_id
        and sent.sent_frame between fixed.created_frame and fixed.end_frame
    asof left join unit_places as place
        on place.unit_id = sent.unit_id and place.frame <= sent.sent_frame
),
typed as (
    select placed.*, kind.metal
    from placed
    join lives as life using (unit_id, life)
    left join unit_kinds as kind on kind.unit_def = life.unit_def
)
select
    team,
    mission,
    count(*) as units_sent,
    coalesce(sum(metal), 0) as metal_sent,
    count(*) filter (where sent_frame = start_frame) as units_sent_at_start,
    coalesce(sum(metal) filter (where sent_frame = start_frame), 0) as metal_sent_at_start,
    median(distance) as distance_at_send
from typed
group by all;

create or replace temp table mission_hits as
with reported as (
    select
        'first' as source,
        frame as earliest_frame,
        frame,
        unit_id,
        team,
        attacker,
        attacker_team,
        cast(x as double) as x,
        cast(z as double) as z
    from first_hits
    union all
    select
        'summed',
        frame - getvariable('damage_frames') + 1,
        frame,
        unit_id,
        team,
        attacker,
        attacker_team,
        null,
        null
    from damage
),
enemy as (
    select row.*
    from reported as row
    join teams as victim on victim.team = row.team
    join teams as attacker on attacker.team = row.attacker_team
    where victim.ally_team <> attacker.ally_team
),
lived as (
    select
        enemy.*,
        life.created_frame,
        owner.from_frame as owned_from,
        owner.until_frame as owned_until
    from enemy
    join ownership as owner
        on owner.unit_id = enemy.unit_id
        and owner.team = enemy.team
        and owner.from_frame <= enemy.frame
        and owner.until_frame >= enemy.earliest_frame
    join lives as life on life.unit_id = owner.unit_id and life.life = owner.life
    qualify row_number() over (
        partition by enemy.source, enemy.frame, enemy.unit_id, enemy.attacker
        order by owner.from_frame desc
    ) = 1
),
sent_side as (
    select
        mission.team,
        mission.mission,
        mission.target_x,
        mission.target_z,
        hit.*,
        least(hit.frame, hit.owned_until, sent.until_frame) as hit_frame,
        greatest(hit.earliest_frame, hit.owned_from, sent.sent_frame) as hit_from
    from mission_windows as mission
    join scored_statuses using (status)
    join mission_sends as sent on sent.team = mission.team and sent.mission = mission.mission
    join lived as hit
        on (hit.unit_id = sent.unit_id and hit.team = mission.team)
        or (hit.attacker = sent.unit_id and hit.attacker_team = mission.team)
    where hit.earliest_frame > mission.start_frame
        and hit.frame >= sent.sent_frame
        and hit.earliest_frame <= sent.until_frame
)
select
    hit.team,
    hit.mission,
    hit.source,
    hit.hit_frame as frame,
    hit.unit_id,
    coalesce(
        (hit.x - hit.target_x) ** 2 + (hit.z - hit.target_z) ** 2,
        (fixed.x - hit.target_x) ** 2 + (fixed.z - hit.target_z) ** 2,
        if(
            place.frame >= hit.created_frame,
            (place.x - hit.target_x) ** 2 + (place.z - hit.target_z) ** 2,
            null
        )
    ) <= getvariable('contact_reach') ** 2 as at_target
from sent_side as hit
left join static_places as fixed
    on fixed.unit_id = hit.unit_id
    and fixed.created_frame = hit.created_frame
asof left join unit_places as place
    on place.unit_id = hit.unit_id and place.frame <= hit.hit_frame
where hit.hit_from <= hit.hit_frame;

create or replace temp table mission_contact as
select
    hit.team,
    hit.mission,
    min(hit.frame) filter (where hit.at_target) as contact_frame,
    min(hit.frame) as first_hit_frame
from mission_hits as hit
join mission_windows as mission using (team, mission)
where hit.frame <= mission.end_frame
group by all;
