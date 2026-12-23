-- The buildings the team remembers as the library has them, where the training's queries
-- have them otherwise and neither side is wrong: run after `remembered.sql` of the army
-- views and before `08_knowledge.sql` of `reason8/army/sql/general`, which reads
-- `view_remembered`. Buildings only: a unit that moves stays as the queries have it.

-- A building the team once saw stays where it stands, also when radar alone showed it last,
-- as the engine shows a player its ghost. The queries add radar's error to its place.
update view_remembered as remembered
set x = life.created_x, z = life.created_z
from moments, unseen_enemies as life
where moments.match_id = remembered.match_id
    and moments.frame = remembered.frame
    and moments.team = remembered.team
    and life.match_id = remembered.match_id
    and life.ally_team = moments.ally_team
    and life.unit_id = remembered.unit_id
    and life.last_seen_frame = remembered.frame - remembered.age
    and life.unseen_from <= remembered.frame
    and life.unseen_until > remembered.frame
    and not remembered.moves;

-- The dead buildings the queries have forgotten, at each moment since, with whether the
-- library still remembers them (`live_structures`: team, frame, unit_id). The queries
-- forget one when the middle of its square of the coverage grid is in sight, the library
-- when all the ground it stood on is, which the export's grid is too coarse to tell.
create or replace temp table forgotten_structures as
select
    moments.match_id,
    moments.frame,
    moments.team,
    life.unit_id,
    life.type,
    life.class_index::smallint as class,
    life.created_x::float as x,
    life.created_z::float as z,
    (moments.frame - life.last_seen_frame)::integer as age,
    live.unit_id is not null as kept
from moments
join unseen_enemies as life
    on life.match_id = moments.match_id
    and life.ally_team = moments.ally_team
    and life.unseen_from <= moments.frame
    and life.unseen_until > moments.frame
    and not life.moves
join structures_seen_gone as gone
    on gone.match_id = life.match_id
    and gone.ally_team = life.ally_team
    and gone.unit_id = life.unit_id
    and gone.until_frame = life.until_frame
    and gone.seen_gone_frame <= moments.frame
join first_sightings as sighted
    on sighted.match_id = life.match_id
    and sighted.ally_team = life.ally_team
    and sighted.unit_id = life.unit_id
    and sighted.from_frame = life.from_frame
    and sighted.first_sighted_frame <= life.last_seen_frame
left join live_structures as live
    on live.team = moments.team
    and live.frame = moments.frame
    and live.unit_id = life.unit_id;

-- Those the library kept count for the queries too, by the export's type, place and age,
-- so that every channel they reach is compared in full.
insert into view_remembered by name
select match_id, frame, team, unit_id, type, class, x, z, age, false as moves
from forgotten_structures
where kept;
