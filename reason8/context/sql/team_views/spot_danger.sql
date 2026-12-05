-- The danger at each metal spot of a team's view (`TeamView.spots`): how much army of
-- each side the team knows within `danger_radius` of the spot, and how far the spot lies
-- from the land the enemy holds and from its own side's. All of it is what the team
-- knows: its own side's units, the enemies in its sight or on its radar, those it saw
-- lately, and the spots it takes to be someone's (`view_spots`).

-- Whether each unit type moves, by the games' units: a radar blip's does, as a unit whose
-- type the team does not know is taken to.
create or replace temp table type_moves as
select unit_types.type, coalesce(bool_or(units.moves), true) as moves
from unit_types
left join units on units.unit_def = unit_types.unit_def
group by all;

-- The army each moment's view counts, where it is: the finished units that move of the
-- viewer's side (`allies`) and the enemies' in its sight or on its radar (`enemies`), as
-- the view has them, and the enemies that move that it saw within
-- `danger_memory_frames` and does not see now (`remembered`), where it last saw them.
create or replace temp table danger_units as
select
    unit.match_id,
    unit.frame,
    unit.team,
    if(unit.side = 2, 'enemies', 'allies') as kind,
    unit.x,
    unit.z
from view_units as unit
left join type_moves on type_moves.type = unit.type
-- on radar only the team knows neither the type nor whether the unit is finished
where (unit.finished or not unit.in_sight) and coalesce(type_moves.moves, true)
union all
select
    moments.match_id,
    moments.frame,
    moments.team,
    'remembered' as kind,
    unit.x,
    unit.z
from moments
join unseen_enemies as unit
    on unit.match_id = moments.match_id
    and unit.ally_team = moments.ally_team
    and unit.unseen_from <= moments.frame
    and unit.unseen_until > moments.frame
    and moments.frame - unit.last_seen_frame <= getvariable('danger_memory_frames')
left join first_sightings
    on first_sightings.match_id = unit.match_id
    and first_sightings.ally_team = unit.ally_team
    and first_sightings.unit_id = unit.unit_id
    and first_sightings.first_sighted_frame <= moments.frame
-- the team knows that a unit it once had in sight stands still; Gaia's units are no
-- enemy's, as no view has them
where (unit.moves or first_sightings.unit_id is null) and unit.owner_ally_team >= 0;

-- Each spot and the squares of `danger_radius` around it that a unit within that of it
-- can stand in.
create or replace temp table spot_squares as
select
    spots.match_id,
    spots.spot_index,
    spots.x,
    spots.z,
    floor(spots.x / getvariable('danger_radius'))::integer + column_step as column_index,
    floor(spots.z / getvariable('danger_radius'))::integer + row_step as row_index
from spots
cross join range(-1, 2) as columns(column_step)
cross join range(-1, 2) as rows(row_step);

-- The army of each kind within `danger_radius` of each spot at each moment: a spot
-- without a row has none.
create or replace temp table spot_army as
select
    unit.match_id,
    unit.frame,
    unit.team,
    spot.spot_index,
    count(*) filter (where unit.kind = 'enemies')::integer as enemies,
    count(*) filter (where unit.kind = 'remembered')::integer as remembered,
    count(*) filter (where unit.kind = 'allies')::integer as allies
from danger_units as unit
join spot_squares as spot
    on spot.match_id = unit.match_id
    and spot.column_index = floor(unit.x / getvariable('danger_radius'))::integer
    and spot.row_index = floor(unit.z / getvariable('danger_radius'))::integer
where (unit.x - spot.x) * (unit.x - spot.x) + (unit.z - spot.z) * (unit.z - spot.z)
    <= getvariable('danger_radius') * getvariable('danger_radius')
group by all;

-- Which spots each moment's view takes to be the enemy's and which its own side's, as one
-- number: moments with the same have the same lands, and most moments share theirs.
create or replace temp table moment_holdings as
select
    match_id,
    frame,
    team,
    hash(list(spot_index * 2 + (state = 3)::integer order by spot_index)) as holding
from view_spots
group by all;

-- How far each spot lies from the nearest spot a view takes to be an enemy's, and from
-- the nearest its own side has (itself included), for every holding of a game: NULL for
-- none.
create or replace temp table holding_lands as
with holdings as (
    select distinct on (match_id, holding) match_id, frame, team, holding
    from moment_holdings
)

select
    holdings.match_id,
    holdings.holding,
    spot.spot_index,
    min(sqrt((held.x - spot.x) * (held.x - spot.x) + (held.z - spot.z) * (held.z - spot.z)))
        filter (where taken.state = 3)::float as enemy_land,
    min(sqrt((held.x - spot.x) * (held.x - spot.x) + (held.z - spot.z) * (held.z - spot.z)))
        filter (where taken.state < 3)::float as own_land
from holdings
join view_spots as taken
    on taken.match_id = holdings.match_id
    and taken.frame = holdings.frame
    and taken.team = holdings.team
join spots as held
    on held.match_id = taken.match_id
    and held.spot_index = taken.spot_index
join spots as spot on spot.match_id = holdings.match_id
group by all;

create or replace temp table spot_lands as
select
    moment.match_id,
    moment.frame,
    moment.team,
    lands.spot_index,
    lands.enemy_land,
    lands.own_land
from moment_holdings as moment
join holding_lands as lands
    on lands.match_id = moment.match_id
    and lands.holding = moment.holding;

-- The danger at every spot of every moment's view (`TeamView.danger`), for the spots
-- with any army near or any spot held: a spot without a row has neither (NaN for no spot
-- held).
create or replace temp table view_spot_danger as
select
    coalesce(army.match_id, lands.match_id) as match_id,
    coalesce(army.frame, lands.frame) as frame,
    coalesce(army.team, lands.team) as team,
    coalesce(army.spot_index, lands.spot_index) as spot_index,
    coalesce(army.enemies, 0) as enemies,
    coalesce(army.remembered, 0) as remembered,
    coalesce(army.allies, 0) as allies,
    coalesce(lands.enemy_land, 'nan'::float) as enemy_land,
    coalesce(lands.own_land, 'nan'::float) as own_land
from spot_army as army
full join spot_lands as lands
    on lands.match_id = army.match_id
    and lands.frame = army.frame
    and lands.team = army.team
    and lands.spot_index = army.spot_index;
