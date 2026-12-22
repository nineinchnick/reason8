-- The engine gives a player an enemy's type while the unit is in sight, and on radar
-- while contact is unbroken since a sighting; contact breaks when the unit is out of both,
-- and the next radar contact is a blip of no type. The army views keep the type for the
-- unit's whole life once in sight, so a remembered unit that moves keeps its type here only
-- when its last contact held a sighting. A structure keeps the type once seen, as a player
-- sees its ghost. Each contact: the overlapping or touching stretches of sight and radar.
create or replace temp table contacts as
with ordered as (
    select
        *,
        max(until_frame) over (
            unit_lines rows between unbounded preceding and 1 preceding
        ) as reached_before
    from sight_lines
    window unit_lines as (
        partition by match_id, ally_team, unit_id order by from_frame, until_frame
    )
),

numbered as (
    select
        *,
        sum(if(reached_before is null or from_frame > reached_before, 1, 0)) over (
            partition by match_id, ally_team, unit_id order by from_frame, until_frame
        ) as contact
    from ordered
)

select match_id, ally_team, unit_id, max(until_frame) as until_frame, bool_or(in_sight) as sighted
from numbered
group by match_id, ally_team, unit_id, contact;

-- A remembered unit was last seen at the end of its last contact (`remembered.sql`).
update view_remembered as remembered
set type = getvariable('radar_type'), class = -1
from moments, contacts
where moments.match_id = remembered.match_id
    and moments.frame = remembered.frame
    and moments.team = remembered.team
    and contacts.match_id = remembered.match_id
    and contacts.ally_team = moments.ally_team
    and contacts.unit_id = remembered.unit_id
    and contacts.until_frame = remembered.frame - remembered.age
    and remembered.moves
    and remembered.class >= 0
    and not contacts.sighted;
