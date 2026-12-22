-- Terrain regions use the map's static vehicle approximation. A crew on
-- another island can be close by distance but unreachable on this ground.
create or replace temp macro terrain_index(x,z) as (
    least(greatest(floor(z/128)::int,0),getvariable('rows')-1)*getvariable('columns')
    + least(greatest(floor(x/128)::int,0),getvariable('columns')-1)
);
with locations as (
    select *, terrain_index(x,z) as source,
        terrain_index(rx,rz) as destination,
        terrain_index((x+coalesce(rx,x))/2,(z+coalesce(rz,z))/2) as midpoint
    from read_parquet(getvariable('sample'),file_row_number=true)
)
select locations.* exclude(source,destination,midpoint,file_row_number),
    coalesce(action_frame<=life.until_frame,true) as available,
    rx is not null and here.region<>0 and here.region=crew.region as connected,
    here.ground as ground,route.ground as route
from locations
join (from read_parquet(getvariable('ownership')) where born<until_frame) life using(unit_id,born)
join terrain here on here.idx=source
join terrain crew on crew.idx=destination
join terrain route on route.idx=midpoint
order by locations.file_row_number;
