-- Factory standing-minutes and busy-minutes (interval union) split by T1 vs T2+.
-- Resolves the exact factory life at each child's creation, merges overlapping build
-- intervals once into disjoint busy spans, and intersects those spans with every
-- ownership span and reporting window (no fixed lookback, no cross-life reuse).
-- Also computes per-game pre-Gantry 20-30m Tier 2+ factory utilization for red-flag checks.
-- Inputs: variables `frames_per_minute`, `last_frame`, `early_gantry_max_frame`;
--         temp tables `standing_spans`, `lives`, `life_events`, `teams`, `unit_meta`.
create or replace temp table factory_busy_spans as
with factory_lives as (
    select
        l.unit_id,
        l.life,
        l.finished_frame,
        l.end_frame,
        e.event_order as created_order
    from lives as l
    join life_events as e
      on e.unit_id = l.unit_id
     and e.life = l.life
     and e.kind = 'created'
    join unit_meta as u on u.unit_def = l.unit_def
    where (u.is_t1_fac or u.is_t2plus_fac)
      and l.finished_frame is not null
),
child_builds as (
    select
        e.builder as factory_unit_id,
        e.event_order as child_created_order,
        l.created_frame as build_start,
        least(coalesce(l.finished_frame, l.end_frame), l.end_frame) as build_end
    from lives as l
    join life_events as e
      on e.unit_id = l.unit_id
     and e.life = l.life
     and e.kind = 'created'
    where e.builder is not null
),
factory_builds as (
    select
        fl.unit_id as factory_unit_id,
        fl.life as factory_life,
        cb.build_start as span_start,
        cb.build_end as span_end
    from child_builds as cb
    join factory_lives as fl
      on fl.unit_id = cb.factory_unit_id
     and fl.finished_frame <= cb.build_start
     and cb.build_start < fl.end_frame
     and fl.created_order < cb.child_created_order
    where cb.build_start < cb.build_end
    qualify row_number() over (
        partition by cb.child_created_order
        order by fl.created_order desc
    ) = 1
),
ordered_builds as (
    select
        factory_unit_id,
        factory_life,
        span_start,
        span_end,
        max(span_end) over (
            partition by factory_unit_id, factory_life
            order by span_start, span_end
            rows between unbounded preceding and 1 preceding
        ) as previous_end
    from factory_builds
),
grouped_builds as (
    select
        factory_unit_id,
        factory_life,
        span_start,
        span_end,
        sum(case when previous_end is null or span_start > previous_end then 1 else 0 end) over (
            partition by factory_unit_id, factory_life
            order by span_start, span_end
            rows between unbounded preceding and current row
        ) as span_group
    from ordered_builds
)
select
    factory_unit_id,
    factory_life,
    min(span_start) as span_start,
    max(span_end) as span_end
from grouped_builds
group by factory_unit_id, factory_life, span_group;

create or replace temp table factory_util_by_side as
with factories as (
    select
        sp.unit_id,
        sp.life,
        sp.ally_team,
        case when u.is_t1_fac then 'T1' else 'T2+' end as tier,
        sp.first_frame as start_frame,
        sp.until_frame as end_frame
    from standing_spans as sp
    join unit_meta as u using (unit_def)
    where u.is_t1_fac or u.is_t2plus_fac
),
windows as (
    select * from (
        values
            ('0-10', 0, 10 * getvariable('frames_per_minute')),
            ('10-20', 10 * getvariable('frames_per_minute'), 20 * getvariable('frames_per_minute')),
            ('20-30', 20 * getvariable('frames_per_minute'), 30 * getvariable('frames_per_minute')),
            ('30+', 30 * getvariable('frames_per_minute'), getvariable('last_frame') + 1)
    ) as v(window_label, window_start, window_end)
    where window_start < getvariable('last_frame') + 1
),
busy as (
    select
        f.unit_id,
        f.life,
        f.start_frame,
        w.window_label,
        sum(
            least(b.span_end, f.end_frame, w.window_end)
            - greatest(b.span_start, f.start_frame, w.window_start)
        ) as busy_frames
    from factories as f
    join factory_busy_spans as b
      on b.factory_unit_id = f.unit_id
     and b.factory_life = f.life
    cross join windows as w
    where greatest(b.span_start, f.start_frame, w.window_start)
        < least(b.span_end, f.end_frame, w.window_end)
    group by f.unit_id, f.life, f.start_frame, w.window_label
)
select
    f.ally_team,
    f.tier,
    w.window_label,
    sum(least(f.end_frame, w.window_end) - greatest(f.start_frame, w.window_start))::bigint
        as standing_frames,
    sum(coalesce(b.busy_frames, 0))::bigint as busy_frames,
    sum(least(f.end_frame, w.window_end) - greatest(f.start_frame, w.window_start))::double
        / getvariable('frames_per_minute') as standing_min,
    sum(coalesce(b.busy_frames, 0))::double
        / getvariable('frames_per_minute') as busy_min
from factories as f
cross join windows as w
left join busy as b using (unit_id, life, start_frame, window_label)
where least(f.end_frame, w.window_end) > greatest(f.start_frame, w.window_start)
group by f.ally_team, f.tier, w.window_label;

create or replace temp table factory_util_t2_by_role as
with factories as (
    select
        sp.unit_id,
        sp.life,
        sp.ally_team,
        sp.role,
        sp.first_frame as start_frame,
        sp.until_frame as end_frame
    from standing_spans as sp
    join unit_meta as u using (unit_def)
    where u.is_t2plus_fac
),
busy as (
    select
        f.unit_id,
        f.life,
        f.start_frame,
        sum(least(b.span_end, f.end_frame) - greatest(b.span_start, f.start_frame)) as busy_frames
    from factories as f
    join factory_busy_spans as b
      on b.factory_unit_id = f.unit_id
     and b.factory_life = f.life
    where greatest(b.span_start, f.start_frame) < least(b.span_end, f.end_frame)
    group by f.unit_id, f.life, f.start_frame
)
select
    f.ally_team,
    f.role,
    sum(f.end_frame - f.start_frame)::bigint as standing_frames,
    sum(coalesce(b.busy_frames, 0))::bigint as busy_frames,
    sum(f.end_frame - f.start_frame)::double / getvariable('frames_per_minute') as standing_min,
    sum(coalesce(b.busy_frames, 0))::double / getvariable('frames_per_minute') as busy_min
from factories as f
left join busy as b using (unit_id, life, start_frame)
group by f.ally_team, f.role;

create or replace temp table factory_util_t2_pre_gantry_20_30 as
with gantry_finished as (
    select
        t.ally_team,
        min(e.frame) as gantry_finished_frame
    from life_events as e
    join teams as t using (team)
    join unit_meta as u on u.unit_def = e.unit_def
    where e.kind = 'finished' and u.is_gantry
    group by t.ally_team
),
sides as (
    select distinct ally_team from teams
),
windows as (
    select
        s.ally_team,
        20 * getvariable('frames_per_minute') as window_start,
        case
            when g.gantry_finished_frame is not null
             and g.gantry_finished_frame < getvariable('early_gantry_max_frame')
                then greatest(20 * getvariable('frames_per_minute'), g.gantry_finished_frame)
            else least(30 * getvariable('frames_per_minute'), getvariable('last_frame') + 1)
        end as window_end
    from sides as s
    left join gantry_finished as g using (ally_team)
),
factories as (
    select
        sp.unit_id,
        sp.life,
        sp.ally_team,
        greatest(sp.first_frame, w.window_start) as start_frame,
        least(sp.until_frame, w.window_end) as end_frame
    from standing_spans as sp
    join unit_meta as u using (unit_def)
    join windows as w using (ally_team)
    where u.is_t2plus_fac
      and w.window_start < w.window_end
      and greatest(sp.first_frame, w.window_start) < least(sp.until_frame, w.window_end)
),
busy as (
    select
        f.unit_id,
        f.life,
        f.start_frame,
        sum(least(b.span_end, f.end_frame) - greatest(b.span_start, f.start_frame)) as busy_frames
    from factories as f
    join factory_busy_spans as b
      on b.factory_unit_id = f.unit_id
     and b.factory_life = f.life
    where greatest(b.span_start, f.start_frame) < least(b.span_end, f.end_frame)
    group by f.unit_id, f.life, f.start_frame
)
select
    f.ally_team,
    sum(f.end_frame - f.start_frame)::bigint as standing_frames,
    sum(coalesce(b.busy_frames, 0))::bigint as busy_frames,
    sum(f.end_frame - f.start_frame)::double / getvariable('frames_per_minute') as standing_min,
    sum(coalesce(b.busy_frames, 0))::double / getvariable('frames_per_minute') as busy_min
from factories as f
left join busy as b using (unit_id, life, start_frame)
group by f.ally_team;
