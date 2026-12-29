-- Aggregate deaths and actual snapshot armies for spatially bounded fight clusters.
-- Assigns each death at most once to prevent double-counting across overlapping fights.
-- Respects exporter `sampled` convention (`frame_end` snapshots follow that frame's events,
-- so initial army strictly uses `< first_frame` and stays NULL without a preceding snapshot),
-- preserves explicit NULL for missing snapshots and truncated 30 s arrival windows,
-- computes symmetric largest-side army and structure-loss indicators for engagement
-- classification, and uses the shared `is_fighter` definition.
-- Inputs: variables `units_file`, `our_ally`, `last_frame`, `sampled`,
--                   `arrival_window_frames`, `engagement_radius_sq`,
--                   `snapshot_tolerance_frames`, `arrival_snapshot_tolerance_frames`;
--         temp tables `fight_clusters`, `fight_cluster_pts`, `enemy_deaths`,
--                     `teams`, `unit_meta`.
create or replace temp table fight_episodes as
with death_candidates as (
    select
        d.death_order,
        d.frame,
        d.ally_team,
        d.killer_ally,
        d.is_static,
        d.is_extractor,
        d.value,
        f.track_id,
        f.last_frame,
        min((d.x - p.x) * (d.x - p.x) + (d.z - p.z) * (d.z - p.z)) as min_dist_sq
    from fight_clusters as f
    join fight_cluster_pts as p using (track_id)
    join enemy_deaths as d
      on d.frame between f.first_frame
                     and least(
                         f.last_frame + getvariable('arrival_window_frames'),
                         getvariable('last_frame')
                     )
     and (d.x - p.x) * (d.x - p.x) + (d.z - p.z) * (d.z - p.z)
         <= getvariable('engagement_radius_sq')
    group by
        d.death_order,
        d.frame,
        d.ally_team,
        d.killer_ally,
        d.is_static,
        d.is_extractor,
        d.value,
        f.track_id,
        f.last_frame
),
assigned_deaths as (
    select *
    from death_candidates
    qualify row_number() over (
        partition by death_order
        order by
            case when frame <= last_frame then 0 else 1 end asc,
            min_dist_sq asc,
            abs(frame - last_frame) asc,
            track_id asc
    ) = 1
),
fight_deaths as (
    select
        track_id,
        sum(case when ally_team = getvariable('our_ally') then value else 0.0 end)
            as ally_lost_value,
        count(*) filter (where ally_team = getvariable('our_ally') and is_static)
            as structures_lost,
        count(*) filter (where is_static) as any_structures_lost,
        count(*) filter (where ally_team = getvariable('our_ally') and is_extractor)
            as extractors_lost,
        sum(
            case
                when ally_team <> getvariable('our_ally')
                 and killer_ally = getvariable('our_ally') then value
                else 0.0
            end
        ) as killed_value
    from assigned_deaths
    group by track_id
),
snap_frames as (
    select distinct frame
    from read_parquet(getvariable('units_file'))
),
snaps as (
    select u.frame, u.team, t.ally_team, u.x, u.z, um.metal
    from read_parquet(getvariable('units_file')) as u
    join teams as t using (team)
    join unit_meta as um on um.unit_def = u.unit_def::varchar
    where u.build_pct >= 100 and um.is_fighter
),
frame_before_map as (
    select
        f.track_id,
        max(sf.frame) as frame_before
    from fight_clusters as f
    join snap_frames as sf
      on sf.frame >= f.first_frame - getvariable('snapshot_tolerance_frames')
     and (
         (getvariable('sampled') = 'frame_start' and sf.frame <= f.first_frame)
         or (getvariable('sampled') <> 'frame_start' and sf.frame < f.first_frame)
     )
    group by f.track_id
),
frame_after_map as (
    select
        f.track_id,
        sf.frame as frame_after
    from fight_clusters as f
    join snap_frames as sf
      on f.first_frame + getvariable('arrival_window_frames') <= getvariable('last_frame')
     and abs(sf.frame - (f.first_frame + getvariable('arrival_window_frames')))
         <= getvariable('arrival_snapshot_tolerance_frames')
    qualify row_number() over (
        partition by f.track_id
        order by
            abs(sf.frame - (f.first_frame + getvariable('arrival_window_frames'))) asc,
            sf.frame asc
    ) = 1
),
frame_last_map as (
    select
        f.track_id,
        sf.frame as frame_last
    from fight_clusters as f
    join snap_frames as sf
      on abs(sf.frame - f.last_frame) <= getvariable('snapshot_tolerance_frames')
    qualify row_number() over (
        partition by f.track_id
        order by
            case
                when getvariable('sampled') = 'frame_start' and sf.frame <= f.last_frame then 0
                when getvariable('sampled') <> 'frame_start' and sf.frame < f.last_frame then 0
                when sf.frame = f.last_frame then 1
                else 2
            end asc,
            abs(sf.frame - f.last_frame) asc,
            sf.frame asc
    ) = 1
),
fight_snaps as (
    select
        f.track_id,
        fb.frame_before,
        fa.frame_after,
        fl.frame_last,
        f.x0,
        f.z0,
        f.x_last,
        f.z_last
    from fight_clusters as f
    left join frame_before_map as fb using (track_id)
    left join frame_after_map as fa using (track_id)
    left join frame_last_map as fl using (track_id)
),
own_before as (
    select
        ts.track_id,
        sum(s.metal) as army_before
    from fight_snaps as ts
    join snaps as s
      on ts.frame_before is not null
     and s.ally_team = getvariable('our_ally')
     and s.frame = ts.frame_before
     and (s.x - ts.x0) * (s.x - ts.x0) + (s.z - ts.z0) * (s.z - ts.z0)
         <= getvariable('engagement_radius_sq')
    group by ts.track_id
),
own_after as (
    select
        ts.track_id,
        sum(s.metal) as army_after
    from fight_snaps as ts
    join snaps as s
      on ts.frame_after is not null
     and s.ally_team = getvariable('our_ally')
     and s.frame = ts.frame_after
     and (s.x - ts.x0) * (s.x - ts.x0) + (s.z - ts.z0) * (s.z - ts.z0)
         <= getvariable('engagement_radius_sq')
    group by ts.track_id
),
side_armies_end as (
    select
        ts.track_id,
        sum(case when s.ally_team = getvariable('our_ally') then s.metal else 0.0 end)
            as our_value,
        sum(case when s.ally_team <> getvariable('our_ally') then s.metal else 0.0 end)
            as enemy_value
    from fight_snaps as ts
    join snaps as s
      on ts.frame_last is not null
     and s.frame = ts.frame_last
     and (s.x - ts.x_last) * (s.x - ts.x_last) + (s.z - ts.z_last) * (s.z - ts.z_last)
         <= getvariable('engagement_radius_sq')
    group by ts.track_id
)
select
    f.track_id,
    f.primary_hurt_kind,
    f.first_frame,
    f.last_frame,
    coalesce(td.ally_lost_value, 0.0) as ally_lost_value,
    coalesce(td.structures_lost, 0) as structures_lost,
    coalesce(td.any_structures_lost, 0) as any_structures_lost,
    coalesce(td.extractors_lost, 0) as extractors_lost,
    coalesce(td.killed_value, 0.0) as killed_value,
    case
        when ts.frame_before is not null then coalesce(ob.army_before, 0.0)
        else null
    end as army_before,
    case
        when ts.frame_after is not null then coalesce(oa.army_after, 0.0)
        else null
    end as army_after,
    case
        when ts.frame_last is not null then coalesce(sa.enemy_value, 0.0)
        else null
    end as enemy_value,
    case
        when ts.frame_last is not null
            then greatest(coalesce(sa.our_value, 0.0), coalesce(sa.enemy_value, 0.0))
        else null
    end as largest_side_army_value,
    f.hit_land,
    f.hit_air,
    f.hit_sea,
    f.hit_other
from fight_clusters as f
left join fight_deaths as td using (track_id)
left join fight_snaps as ts using (track_id)
left join own_before as ob using (track_id)
left join own_after as oa using (track_id)
left join side_armies_end as sa using (track_id)
order by f.track_id asc;
