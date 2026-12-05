-- The error radar adds to a unit's place: drawn uniformly in a disc of `radar_error` map
-- units from a hash of the unit and the stretch of `radar_error_frames` the frame is in, so
-- that it is the same each time. The hash is the one of
-- `reason8.context.army_loader.radar_error`: 64-bit arithmetic that wraps around, done here
-- in 128 bits and cut to 64.

create or replace macro wrapping_product(left_factor, right_factor) as
    (
        (left_factor::uhugeint * right_factor::uhugeint)
        & 18446744073709551615::uhugeint
    )::ubigint;

create or replace macro radar_key(unit_id, frame) as
    xor(
        wrapping_product(unit_id, 11400714819323198485),
        wrapping_product(frame // getvariable('radar_error_frames'), 13787848793156543929)
    );

create or replace macro half_scrambled(key) as
    wrapping_product(xor(key, key >> 31), 10723151780598845931);

create or replace macro scrambled(key) as
    xor(half_scrambled(key), half_scrambled(key) >> 29);

-- A key's top 53 bits as a number from 0 to 1.
create or replace macro unit_interval(key) as
    (key >> 11)::double / 9007199254740992;

-- The error as {x, z}: the first scrambling gives the radius, the second the angle.
create or replace macro radar_error(unit_id, frame) as
    {
        'x': (
            getvariable('radar_error')
            * sqrt(unit_interval(scrambled(radar_key(unit_id, frame))))
            * cos(2 * pi() * unit_interval(scrambled(scrambled(radar_key(unit_id, frame)))))
        )::float,
        'z': (
            getvariable('radar_error')
            * sqrt(unit_interval(scrambled(radar_key(unit_id, frame))))
            * sin(2 * pi() * unit_interval(scrambled(scrambled(radar_key(unit_id, frame)))))
        )::float
    };
