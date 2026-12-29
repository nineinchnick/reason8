-- Build mobile victim tracks over fight frame windows from positions.parquet + units.parquet.
-- Prefers higher-cadence positions.parquet over units.parquet and breaks duplicate rows
-- within a source deterministically by file_row_number, then coordinates.
-- Filters scans to mobile victim units damaged by opposing or unknown attackers during
-- fight windows across both sides to keep runtime fast and symmetric.
-- Inputs: variables `positions_file`, `units_file`, `has_positions`, `last_frame`,
--                   `arrival_window_frames`;
--         temp tables `fight_clusters`, `unit_damage_intervals`, `ownership`, `lives`,
--                     `teams`, `unit_meta`.
create or replace temp table mobile_tracks as
with combat_damage as (
    select
        d.unit_id,
        d.unit_def,
        d.team,
        d.interval_start,
        d.interval_end
    from unit_damage_intervals as d
    join teams as vt on vt.team = d.team
    left join teams as att on att.team = d.attacker_team
    where (
          (d.attacker_team is null or d.attacker_team < 0)
          or (att.team is not null and att.ally_team <> vt.ally_team)
      )
      and d.damage is not null
      and (d.damage > 0 or d.bad_damage)
),
fight_span as (
    select
        min(first_frame) as min_first_frame,
        least(
            max(last_frame) + getvariable('arrival_window_frames'),
            getvariable('last_frame')
        ) as max_end_frame
    from fight_clusters
),
victim_windows as (
    select
        d.unit_id,
        min(l.created_frame) as min_frame,
        max(least(d.interval_end, o.until_frame)) as max_frame
    from combat_damage as d
    join fight_span as fs
      on d.interval_end >= fs.min_first_frame
     and d.interval_start <= fs.max_end_frame
    join ownership as o
      on o.unit_id = d.unit_id
     and o.team = d.team
     and (d.unit_def is null or o.unit_def = d.unit_def)
     and o.from_frame <= d.interval_end
     and o.until_frame >= d.interval_start
    join lives as l
      on l.unit_id = o.unit_id
     and l.life = o.life
    join unit_meta as v_um on v_um.unit_def = l.unit_def
    where not v_um.is_static
      and exists (
          select 1
          from fight_clusters as f
          where least(d.interval_end, o.until_frame) >= f.first_frame
            and d.interval_start <= least(
                f.last_frame + getvariable('arrival_window_frames'),
                getvariable('last_frame')
            )
      )
    group by d.unit_id
),
raw_tracks as (
    select
        p.unit_id,
        p.frame,
        p.x,
        p.z,
        0 as source_priority,
        p.file_row_number as source_order
    from read_parquet(getvariable('positions_file'), file_row_number = true) as p
    join victim_windows as vw
      on vw.unit_id = p.unit_id
     and p.frame between vw.min_frame and vw.max_frame
    where getvariable('has_positions')
    union all
    select
        u.unit_id,
        u.frame,
        u.x,
        u.z,
        1 as source_priority,
        u.file_row_number as source_order
    from read_parquet(getvariable('units_file'), file_row_number = true) as u
    join victim_windows as vw
      on vw.unit_id = u.unit_id
     and u.frame between vw.min_frame and vw.max_frame
)
select unit_id, frame, x, z
from raw_tracks
qualify row_number() over (
    partition by unit_id, frame
    order by source_priority asc, source_order asc, x asc, z asc
) = 1
order by unit_id asc, frame asc;
