-- Resolve raw_unit_damage flush frames into exact inclusive aggregation intervals
-- [interval_start, interval_end] respecting exporter `sampled` and `damage_frames` rules.
-- Shared by diagnose_fights_prep.sql, diagnose_tracks.sql, and diagnose_fight_domains.sql.
-- Inputs: variables `last_frame`, `damage_frames`, `sampled`; temp table `raw_unit_damage`.
create or replace temp table unit_damage_intervals as
select
    d.damage_order,
    d.frame,
    case
        when d.frame = 0 then 0
        when getvariable('sampled') = 'frame_start' then
            case
                when d.frame = getvariable('last_frame')
                 and d.frame % getvariable('damage_frames') <> 0
                    then (d.frame // getvariable('damage_frames'))
                        * getvariable('damage_frames')
                else greatest(0, d.frame - getvariable('damage_frames'))
            end
        when d.frame = getvariable('last_frame')
         and d.frame % getvariable('damage_frames') <> 0
            then (d.frame // getvariable('damage_frames')) * getvariable('damage_frames') + 1
        else greatest(0, d.frame - getvariable('damage_frames') + 1)
    end as interval_start,
    case
        when d.frame = 0 then 0
        when getvariable('sampled') = 'frame_start'
         and not (
             d.frame = getvariable('last_frame')
             and d.frame % getvariable('damage_frames') <> 0
         )
            then d.frame - 1
        else d.frame
    end as interval_end,
    d.unit_id,
    d.unit_def,
    d.team,
    d.attacker,
    d.attacker_def,
    d.attacker_team,
    d.damage,
    d.bad_damage
from raw_unit_damage as d;
