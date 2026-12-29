-- Broken-down standing metal, build power, and extractor counts at reached checkpoints.
-- Emits explicit 0.0 rows for eliminated sides and roles at every reached checkpoint.
-- Inputs: temp tables `standing_spans`, `unit_meta`, `teams`, `cuts` (minute, frame).
create or replace temp table standing_by_side_totals as
with sides as (
    select distinct ally_team from teams
),
grid as (
    select c.minute, c.frame, s.ally_team
    from cuts as c
    cross join sides as s
),
agg as (
    select
        c.minute,
        sp.ally_team,
        sum(case when u.is_builder_bp then u.bp else 0.0 end) as builder_bp,
        sum(case when u.is_extractor then 1 else 0 end) as extractors
    from standing_spans as sp
    join unit_meta as u using (unit_def)
    join cuts as c on sp.first_frame <= c.frame and sp.until_frame > c.frame
    group by c.minute, sp.ally_team
)
select
    g.minute,
    g.ally_team,
    coalesce(a.builder_bp, 0.0) as builder_bp,
    coalesce(a.extractors, 0) as extractors
from grid as g
left join agg as a using (minute, ally_team);

create or replace temp table standing_by_side as
select
    c.minute,
    sp.ally_team,
    u.category,
    sum(u.metal) as metal,
    count(*) as unit_count
from standing_spans as sp
join unit_meta as u using (unit_def)
join cuts as c on sp.first_frame <= c.frame and sp.until_frame > c.frame
group by c.minute, sp.ally_team, u.category;

create or replace temp table standing_by_role as
with active_roles as (
    select distinct ally_team, role from teams
),
grid as (
    select c.minute, c.frame, ar.ally_team, ar.role
    from cuts as c
    cross join active_roles as ar
),
agg as (
    select
        c.minute,
        sp.ally_team,
        sp.role,
        sum(case when u.is_fighter then u.metal else 0.0 end) as fighting,
        sum(case when u.category = 'fighting_land' then u.metal else 0.0 end) as fighting_land,
        sum(case when u.category = 'fighting_air' then u.metal else 0.0 end) as fighting_air,
        sum(case when u.category = 'fighting_sea' then u.metal else 0.0 end) as fighting_sea,
        sum(case when u.category = 'economy' then u.metal else 0.0 end) as economy,
        sum(case when u.category = 'build_turret' then u.metal else 0.0 end) as turret,
        sum(case when u.category = 'build_con' then u.metal else 0.0 end) as con,
        sum(
            case when u.category in ('factory_t1', 'factory_t2plus') then u.metal else 0.0 end
        ) as factory,
        sum(case when u.is_extractor then 1 else 0 end) as extractors,
        sum(u.metal) as total_metal
    from standing_spans as sp
    join unit_meta as u using (unit_def)
    join cuts as c on sp.first_frame <= c.frame and sp.until_frame > c.frame
    group by c.minute, sp.ally_team, sp.role
)
select
    g.minute,
    g.ally_team,
    g.role,
    coalesce(a.fighting, 0.0) as fighting,
    coalesce(a.fighting_land, 0.0) as fighting_land,
    coalesce(a.fighting_air, 0.0) as fighting_air,
    coalesce(a.fighting_sea, 0.0) as fighting_sea,
    coalesce(a.economy, 0.0) as economy,
    coalesce(a.turret, 0.0) as turret,
    coalesce(a.con, 0.0) as con,
    coalesce(a.factory, 0.0) as factory,
    coalesce(a.extractors, 0) as extractors,
    coalesce(a.total_metal, 0.0) as total_metal
from grid as g
left join agg as a using (minute, ally_team, role);
