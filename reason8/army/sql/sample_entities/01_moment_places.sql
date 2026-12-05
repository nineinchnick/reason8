-- The places a moment's entities are picked by and placed from: its open threats, the
-- most recent first, up to `max_threats`. The first is the centre every place is relative
-- to.
create or replace temp table moment_places as
with open_threats as (
    select
        match_id,
        team,
        moment_index,
        (list({'x': x::double, 'z': z::double} order by threat_number))[
            1:getvariable('max_threats')
        ] as places,
        (list(x order by threat_number))[1] as centre_x,
        (list(z order by threat_number))[1] as centre_z
    from moment_threats
    group by all
)

select
    moment.match_id,
    moment.team,
    moment.moment_index,
    moment.frame,
    open_threats.places,
    open_threats.centre_x,
    open_threats.centre_z
from sample_moments as moment
join open_threats
    on open_threats.match_id = moment.match_id
    and open_threats.team = moment.team
    and open_threats.moment_index = moment.moment_index;
