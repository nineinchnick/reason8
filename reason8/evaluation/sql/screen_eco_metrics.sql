-- Stage-specific economy screen summaries from already-initialized diagnose temp tables.
-- Computes 5:00 standing fighting army, builder BP, and seats with a finished factory by
-- frame 9000, plus strict 10-20m [18000, 36000) Tech-seat Tier 2+ factory utilization.
-- Inputs: variables `frames_per_minute`, `screen_ally`, `screen_opp_ally`;
--         temp tables `standing_by_side`, `standing_by_side_totals`, `standing_spans`,
--                     `factory_busy_spans`, `life_events`, `teams`, `unit_meta`.
create or replace temp table screen_5m_summary as
with our_army as (
    select coalesce(sum(metal), 0.0)::double / 1000.0 as army_k
    from standing_by_side
    where minute = 5
      and ally_team = getvariable('screen_ally')
      and category in ('fighting_land', 'fighting_air', 'fighting_sea')
),
opp_army as (
    select coalesce(sum(metal), 0.0)::double / 1000.0 as army_k
    from standing_by_side
    where minute = 5
      and ally_team = getvariable('screen_opp_ally')
      and category in ('fighting_land', 'fighting_air', 'fighting_sea')
),
our_bp as (
    select coalesce(max(builder_bp), 0.0)::double as builder_bp
    from standing_by_side_totals
    where minute = 5
      and ally_team = getvariable('screen_ally')
),
our_facs as (
    select count(distinct e.team)::bigint as seats_with_factory
    from life_events as e
    join teams as t using (team)
    join unit_meta as u on u.unit_def = e.unit_def
    where e.life > 0
      and e.kind = 'finished'
      and (u.is_t1_fac or u.is_t2plus_fac)
      and e.frame <= 5 * getvariable('frames_per_minute')
      and t.ally_team = getvariable('screen_ally')
),
our_seats as (
    select count(*)::bigint as seat_count
    from teams
    where ally_team = getvariable('screen_ally')
)
select
    our_army.army_k as our_army_5m_k,
    opp_army.army_k as opp_army_5m_k,
    our_bp.builder_bp as our_builder_bp_5m,
    our_facs.seats_with_factory as our_seats_with_factory_5m,
    our_seats.seat_count as our_seat_count
from our_army, opp_army, our_bp, our_facs, our_seats;

create or replace temp table screen_tech_10_20 as
with window_bounds as (
    select
        10 * getvariable('frames_per_minute') as win_start,
        20 * getvariable('frames_per_minute') as win_end
),
factories as (
    select
        sp.unit_id,
        sp.life,
        greatest(sp.first_frame, wb.win_start) as start_frame,
        least(sp.until_frame, wb.win_end) as end_frame
    from standing_spans as sp
    join unit_meta as u using (unit_def)
    cross join window_bounds as wb
    where u.is_t2plus_fac
      and sp.ally_team = getvariable('screen_ally')
      and sp.role = 'tech'
      and greatest(sp.first_frame, wb.win_start) < least(sp.until_frame, wb.win_end)
),
busy as (
    select
        f.unit_id,
        f.life,
        f.start_frame,
        sum(
            least(b.span_end, f.end_frame) - greatest(b.span_start, f.start_frame)
        )::bigint as busy_frames
    from factories as f
    join factory_busy_spans as b
      on b.factory_unit_id = f.unit_id
     and b.factory_life = f.life
    where greatest(b.span_start, f.start_frame) < least(b.span_end, f.end_frame)
    group by f.unit_id, f.life, f.start_frame
)
select
    coalesce(sum(f.end_frame - f.start_frame), 0)::bigint as standing_frames,
    coalesce(sum(coalesce(b.busy_frames, 0)), 0)::bigint as busy_frames
from factories as f
left join busy as b using (unit_id, life, start_frame);
