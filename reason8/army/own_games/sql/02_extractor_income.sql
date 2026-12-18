-- What each extractor makes a second, from ``lives``, ``unit_kinds`` (with
-- ``extracts_metal``) and ``spots`` (the map's metal spots: x, z, metal): its type's rate
-- times the metal of the spot it stands on, within `spot_reach` (``measured_as`` 'spot'),
-- or of the map's median spot when it stands on none ('map median'), times
-- `metal_map_scale`. It comes from the map and the unit definitions alone, so it is fitted
-- on no game and sees nothing after the extractor's death.
create or replace temp table extractor_income as
with extractor as (
    select life.unit_id, life.life, life.unit_def, life.x, life.z, life.created_frame,
        life.end_frame, kind.extracts_metal
    from lives as life
    join unit_kinds as kind using (unit_def)
    where kind.kind = 'extractor'
),
nearest as (
    select
        extractor.unit_id,
        extractor.life,
        arg_min(spot.metal, (spot.x - extractor.x) ** 2 + (spot.z - extractor.z) ** 2)
            as spot_metal,
        min(sqrt((spot.x - extractor.x) ** 2 + (spot.z - extractor.z) ** 2)) as spot_distance
    from extractor
    cross join spots as spot
    group by all
),
typical as (
    select median(metal) as metal from spots
)
select
    extractor.*,
    nearest.spot_distance,
    if(nearest.spot_distance <= getvariable('spot_reach'), 'spot', 'map median')
        as measured_as,
    extractor.extracts_metal * getvariable('metal_map_scale')
        * if(nearest.spot_distance <= getvariable('spot_reach'), nearest.spot_metal, typical.metal)
        as metal_per_second
from extractor
left join nearest using (unit_id, life)
cross join typical;
