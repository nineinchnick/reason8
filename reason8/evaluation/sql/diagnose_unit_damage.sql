-- Load non-paralyzing unit damage rows from state.unit_damage.parquet once per game.
-- Inputs: variable `unit_damage_file`.
create or replace temp table raw_unit_damage as
select
    file_row_number as damage_order,
    frame,
    unit_id,
    unit_def::varchar as unit_def,
    team,
    attacker,
    attacker_def::varchar as attacker_def,
    attacker_team,
    damage::double as damage,
    (damage is not null and not isfinite(damage::double)) as bad_damage
from read_parquet(getvariable('unit_damage_file'), file_row_number = true)
where damage is not null
  and (damage > 0 or not isfinite(damage::double));
