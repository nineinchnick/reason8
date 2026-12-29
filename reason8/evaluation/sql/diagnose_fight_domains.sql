-- Local attacker domain damage per fight cluster from unit_damage_intervals.
-- Matches reason8.analysis.threat_outcomes.damage_places: counts opposing attackers and
-- unknown attackers (`attacker_team is null or attacker_team < 0`) across both sides while
-- excluding same-ally friendly damage, resolves victim ownership/life across the damage
-- aggregation interval using recorded victim team and unit_def (explicitly dropping
-- ambiguous reused IDs where >1 distinct life of the same (unit_id, team, unit_def)
-- overlapped the interval), keeps static/unclassified damage in the domain denominator
-- (`damage_other`), and retains only damage within `engagement_radius_elmos` of hurt points.
-- Inputs: variables `last_frame`, `arrival_window_frames`, `engagement_radius_elmos`,
--                   `engagement_radius_sq`;
--         temp tables `fight_clusters`, `fight_cluster_pts`, `unit_damage_intervals`,
--                     `ownership`, `lives`, `mobile_tracks`, `teams`, `unit_meta`.
-- Prevent DuckDB from falling back to a nested-loop ASOF join when `qualify`
-- underestimates `with_life` cardinality against a large `mobile_tracks` table.
set asof_loop_join_threshold = 0;

create or replace temp table fight_damage_domains as
with combat_damage as (
    select
        d.damage_order,
        d.frame,
        d.interval_start,
        d.interval_end,
        d.unit_id,
        d.unit_def as victim_def,
        d.team as victim_team,
        case
            when att_um.domain in ('land', 'air', 'sea') then att_um.domain
            else 'other'
        end as attacker_domain,
        d.damage,
        d.bad_damage
    from unit_damage_intervals as d
    join teams as vt on vt.team = d.team
    left join teams as att on att.team = d.attacker_team
    left join unit_meta as att_um on att_um.unit_def = d.attacker_def
    where (
          (d.attacker_team is null or d.attacker_team < 0)
          or (att.team is not null and att.ally_team <> vt.ally_team)
      )
      and d.damage is not null
      and (d.damage > 0 or d.bad_damage)
),
life_candidates as (
    select
        d.damage_order,
        d.frame,
        d.interval_start,
        d.interval_end,
        d.unit_id,
        d.attacker_domain,
        d.damage,
        d.bad_damage,
        o.life,
        o.from_frame,
        o.until_frame,
        l.created_frame,
        l.x as birth_x,
        l.z as birth_z,
        v_um.is_static
    from combat_damage as d
    join ownership as o
      on o.unit_id = d.unit_id
     and o.team = d.victim_team
     and (d.victim_def is null or o.unit_def = d.victim_def)
     and o.from_frame <= d.interval_end
     and o.until_frame >= d.interval_start
    join lives as l
      on l.unit_id = o.unit_id
     and l.life = o.life
    join unit_meta as v_um on v_um.unit_def = l.unit_def
),
life_counts as (
    select
        damage_order,
        count(distinct life) as life_count
    from life_candidates
    group by damage_order
),
with_life as (
    select
        c.damage_order,
        c.frame,
        c.interval_start,
        least(c.interval_end, c.until_frame) as position_frame,
        c.unit_id,
        c.attacker_domain,
        c.damage,
        c.bad_damage,
        c.created_frame,
        c.birth_x,
        c.birth_z,
        c.is_static
    from life_candidates as c
    join life_counts as cnt using (damage_order)
    where cnt.life_count = 1
    qualify row_number() over (
        partition by c.damage_order
        order by c.until_frame desc, c.from_frame desc
    ) = 1
),
placed as (
    select
        wl.frame,
        wl.interval_start,
        wl.position_frame,
        wl.attacker_domain,
        wl.damage,
        wl.bad_damage,
        case
            when wl.is_static then wl.birth_x::double
            when mt.frame is not null and mt.frame >= wl.created_frame then mt.x::double
            else wl.birth_x::double
        end as victim_x,
        case
            when wl.is_static then wl.birth_z::double
            when mt.frame is not null and mt.frame >= wl.created_frame then mt.z::double
            else wl.birth_z::double
        end as victim_z
    from with_life as wl
    asof left join mobile_tracks as mt
      on wl.unit_id = mt.unit_id
     and wl.position_frame >= mt.frame
),
fight_boxes as (
    select
        f.track_id,
        f.first_frame,
        least(
            f.last_frame + getvariable('arrival_window_frames'),
            getvariable('last_frame')
        ) as end_frame,
        min(pt.x) - getvariable('engagement_radius_elmos') as min_x,
        max(pt.x) + getvariable('engagement_radius_elmos') as max_x,
        min(pt.z) - getvariable('engagement_radius_elmos') as min_z,
        max(pt.z) + getvariable('engagement_radius_elmos') as max_z
    from fight_clusters as f
    join fight_cluster_pts as pt using (track_id)
    group by f.track_id, f.first_frame, f.last_frame
)
select
    f.track_id,
    sum(case when p.attacker_domain = 'land' then p.damage else 0.0 end) as damage_land,
    sum(case when p.attacker_domain = 'air' then p.damage else 0.0 end) as damage_air,
    sum(case when p.attacker_domain = 'sea' then p.damage else 0.0 end) as damage_sea,
    sum(case when p.attacker_domain = 'other' then p.damage else 0.0 end) as damage_other,
    bool_or(p.bad_damage) as bad_damage
from fight_boxes as f
join placed as p
  on p.position_frame >= f.first_frame
 and p.interval_start <= f.end_frame
 and p.victim_x between f.min_x and f.max_x
 and p.victim_z between f.min_z and f.max_z
 and exists (
     select 1
     from fight_cluster_pts as pt
     where pt.track_id = f.track_id
       and (p.victim_x - pt.x) * (p.victim_x - pt.x)
           + (p.victim_z - pt.z) * (p.victim_z - pt.z)
           <= getvariable('engagement_radius_sq')
 )
group by f.track_id;
