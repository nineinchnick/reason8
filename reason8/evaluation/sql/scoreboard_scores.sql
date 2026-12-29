-- Ownership includes the destruction frame. Standing and health exclude it.
create temp table standing as
select o.unit_id, o.life, o.team, p.ours, k.army, k.metal, k.extractor,
    greatest(o.from_frame, l.finished_frame) as first_frame,
    least(o.until_frame + 1, l.end_frame) as until_frame
from ownership o
join lives l using (unit_id, life)
join players p using (team)
join unit_kinds k on k.unit_def = o.unit_def
where l.finished_frame <= o.until_frame;

with assets as (
    select period, ours, sum(metal) as assets, countif(extractor) as mex
    from standing join cuts on first_frame <= cutoff and until_frame > cutoff
    group by all
), losses as (
    select period, ours, sum(metal) as lost, sum(metal) filter (army) as fighters_lost,
        -- Armada loses far more metal in scouts than Cortex. Leaving them out flatters it.
        sum(metal) filter (army or class = 'scout') as army_lost,
        countif(class = 'commander') as commanders
    from life_events e
    join lives l using (unit_id, life)
    join players using (team)
    join unit_kinds k on k.unit_def = e.unit_def
    join cuts on e.frame <= cutoff
    where e.kind = 'destroyed' and l.finished_frame <= e.frame and not coalesce(reclaimed, false)
    group by all
), damage as (
    select period, victim.ours,
        sum(least(d.damage::double / nullif(k.health, 0), 1) * k.metal) as taken
    from read_parquet(getvariable('unit_damage_file')) d
    join players victim on victim.team = d.team
    join players attacker on attacker.team = d.attacker_team
    join unit_kinds k using (unit_def)
    join cuts on d.frame <= cutoff
    where victim.ours <> attacker.ours and k.army
    group by all
), tracks as (
    select frame, unit_id, health_pct from read_parquet(getvariable('units_file'))
    where build_pct >= 100
    union all
    select frame, unit_id, health_pct from read_parquet(getvariable('positions_file'))
), health as (
    select frame, ours, frame - lag(frame) over history as gap,
        (health_pct - lag(health_pct) over history) / 100.0 * metal as change
    from tracks t
    join standing s on t.unit_id = s.unit_id and t.frame >= s.first_frame
        and t.frame < least(s.until_frame, getvariable('last_frame'))
    where s.army
    window history as (partition by s.unit_id, s.life, s.first_frame order by frame)
), repair as (
    select period, ours, sum(greatest(change, 0)) as regained,
        sum(greatest(-change, 0)) as dropped
    from health join cuts on frame < cutoff
    where gap <= 60
    group by all
), production as (
    select period, ours,
        countif(extractor and tech >= 2) as t2_mex,
        countif(list_contains(getvariable('fusions'), unit_def)) as fus,
        countif(list_contains(getvariable('advanced_fusions'), unit_def)) as afus,
        countif(list_contains(getvariable('advanced_geothermals'), unit_def)) as ageo,
        sum(metal) filter (
            list_contains(getvariable('fusions'), unit_def)
            or list_contains(getvariable('advanced_fusions'), unit_def)
            or list_contains(getvariable('advanced_geothermals'), unit_def)
            or list_contains(getvariable('advanced_converters'), unit_def)
        ) as t2_eco,
        sum(metal) filter (t3_army) as t3_army
    from events join players using (team) join unit_kinds using (unit_def)
    join cuts on frame <= cutoff
    where kind = 'finished'
    group by all
), gantries as (
    select period, ours, countif(kind = 'created') as gantry_started,
        countif(kind = 'finished') as gantry_finished
    from events join players using (team) join cuts on frame <= cutoff
    where unit_def in (select unnest(getvariable('gantries')))
    group by all
)
select * exclude (cutoff) from (select *, unnest([true, false]) as ours from cuts)
left join assets using (period, ours)
left join losses using (period, ours)
left join damage using (period, ours)
left join repair using (period, ours)
left join production using (period, ours)
left join gantries using (period, ours)
order by cutoff, period, ours;
