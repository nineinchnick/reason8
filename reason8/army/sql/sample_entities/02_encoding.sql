-- How a sample writes numbers (`reason8.army.samples`): whole numbers in a few bytes.

-- The square of the distance from a place to the nearest of some places.
create or replace macro squared_distance_to_nearest(x, z, places) as
    list_min(
        list_transform(
            places,
            lambda place:
            (x::double - place.x) * (x::double - place.x)
            + (z::double - place.z) * (z::double - place.z)
        )
    );

-- A number rounded to a whole one (halves to the even one) within some bounds; 0 for
-- none.
create or replace macro rounded_within(value, lowest, highest) as
    if(
        isnan(value::double),
        0,
        greatest(least(round_even(value::double, 0), highest), lowest)
    );

-- A distance in map units, in 16 bits.
create or replace macro map_units(value) as
    rounded_within(value, -32000, 32000)::smallint;

-- A count from 0 to 255.
create or replace macro byte(value) as
    rounded_within(value, 0, 255)::utinyint;

-- Health in percent; 255 when it is not known.
create or replace macro health_percent(health) as
    if(isnan(health), 255, byte(health * 100::float))::utinyint;
