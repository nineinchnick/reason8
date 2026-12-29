-- Prepare inter-ally combat deaths and hurt events for symmetric fight clustering.
-- Uses 00_ownership.sql tables (`life_events`, `lives`, `ownership`, `standing_spans`)
-- and reuses only the noncombat cause exclusions (-10, -17, -18, -19, -21) from
-- 01_death_chains.sql for unnamed-destroyer fallback across first hits (`fight_hits`)
-- and repeated interval damage (`unit_damage_intervals`).
-- Clusters combat hits and deaths across BOTH sides so fight boundaries and exchange
-- shares are symmetric (`our_exchange + opp_exchange = 100%`).
-- Inputs: variables `hits_file`, `arrival_window_frames`, `structure_proximity_radius_sq`;
--         temp tables `life_events`, `lives`, `ownership`, `standing_spans`,
--                     `unit_damage_intervals`, `teams`, `unit_meta`.
create or replace temp table fight_hits as
select
    file_row_number as hit_order,
    frame,
    unit_id,
    unit_def::varchar as unit_def,
    team,
    x,
    z,
    by_team,
    by_def::varchar as by_def,
    damage
from read_parquet(getvariable('hits_file'), file_row_number = true)
where not coalesce(paralyzer, false);

create or replace temp table enemy_deaths as
with destroyed_finished as (
    select
        lf.event_order as death_order,
        lf.frame,
        lf.unit_id,
        lf.life,
        lf.unit_def,
        lf.team,
        t.ally_team,
        lf.x,
        lf.z,
        lf.by_team,
        lf.weapon_def,
        um.kind as unit_kind,
        um.is_static,
        um.is_extractor,
        um.value
    from life_events as lf
    join lives as l using (unit_id, life)
    join teams as t using (team)
    join unit_meta as um on um.unit_def = lf.unit_def
    where lf.kind = 'destroyed'
      and not lf.reclaimed
      and l.finished_frame is not null
      and l.finished_frame <= lf.frame
),
damage_life_candidates as (
    select
        ud.damage_order,
        ud.frame,
        ud.interval_start,
        ud.interval_end,
        ud.unit_id,
        ud.team,
        ud.attacker_team,
        ud.damage,
        o.life,
        o.from_frame,
        o.until_frame
    from unit_damage_intervals as ud
    join ownership as o
      on o.unit_id = ud.unit_id
     and o.team = ud.team
     and (ud.unit_def is null or o.unit_def = ud.unit_def)
     and o.from_frame <= ud.interval_end
     and o.until_frame >= ud.interval_start
    where ud.attacker_team is not null
      and ud.attacker_team >= 0
      and ud.damage is not null
      and ud.damage > 0
      and isfinite(ud.damage)
),
damage_life_counts as (
    select
        damage_order,
        count(distinct life) as life_count
    from damage_life_candidates
    group by damage_order
),
resolved_damage_hits as (
    select
        c.unit_id,
        c.life,
        c.team,
        c.from_frame as owner_from_frame,
        least(c.interval_end, c.until_frame) as hit_frame,
        c.attacker_team as killer_team,
        c.damage,
        c.damage_order
    from damage_life_candidates as c
    join damage_life_counts as cnt using (damage_order)
    where cnt.life_count = 1
    qualify row_number() over (
        partition by c.damage_order
        order by c.until_frame desc, c.from_frame desc
    ) = 1
),
-- Combine first hits (`fight_hits`) and repeated interval damage (`resolved_damage_hits`),
-- constrained to current life, current owner, and combat causes
-- (excluding self-destruct -10, script/bomb -17, kamikaze -18, decay -19, lua -21).
fallback_candidates as (
    select
        d.death_order,
        o.from_frame as owner_from_frame,
        h.frame as hit_frame,
        h.by_team as killer_team,
        0.0::double as unit_damage_amount,
        coalesce(h.damage, 0.0)::double as hit_damage_amount,
        0 as source_rank,
        h.hit_order as source_order
    from destroyed_finished as d
    join ownership as o
      on o.unit_id = d.unit_id
     and o.life = d.life
     and o.team = d.team
     and d.frame between o.from_frame and o.until_frame
    join fight_hits as h
      on h.unit_id = d.unit_id
     and h.team = d.team
     and h.frame between greatest(
         o.from_frame, d.frame - getvariable('arrival_window_frames')
     ) and d.frame
     and h.by_team >= 0
    join teams as kt on kt.team = h.by_team
    where (d.by_team is null or d.by_team < 0)
      and coalesce(d.weapon_def, 0) not in (-10, -17, -18, -19, -21)
      and kt.ally_team <> d.ally_team
    union all
    select
        d.death_order,
        o.from_frame as owner_from_frame,
        rd.hit_frame,
        rd.killer_team,
        rd.damage as unit_damage_amount,
        0.0::double as hit_damage_amount,
        1 as source_rank,
        rd.damage_order as source_order
    from destroyed_finished as d
    join ownership as o
      on o.unit_id = d.unit_id
     and o.life = d.life
     and o.team = d.team
     and d.frame between o.from_frame and o.until_frame
    join resolved_damage_hits as rd
      on rd.unit_id = d.unit_id
     and rd.life = d.life
     and rd.team = d.team
     and rd.owner_from_frame = o.from_frame
     and rd.hit_frame between greatest(
         o.from_frame, d.frame - getvariable('arrival_window_frames')
     ) and d.frame
    join teams as kt on kt.team = rd.killer_team
    where (d.by_team is null or d.by_team < 0)
      and coalesce(d.weapon_def, 0) not in (-10, -17, -18, -19, -21)
      and kt.ally_team <> d.ally_team
),
fallback_grouped as (
    select
        death_order,
        owner_from_frame,
        hit_frame,
        killer_team,
        greatest(sum(unit_damage_amount), sum(hit_damage_amount)) as damage,
        min(source_rank) as min_source_rank,
        min(source_order) as min_source_order
    from fallback_candidates
    group by death_order, owner_from_frame, hit_frame, killer_team
),
fallback_killer as (
    select
        death_order,
        killer_team
    from fallback_grouped
    qualify row_number() over (
        partition by death_order
        order by
            owner_from_frame desc,
            hit_frame desc,
            damage desc,
            killer_team asc,
            min_source_rank asc,
            min_source_order asc
    ) = 1
),
resolved as (
    select
        d.death_order,
        d.frame,
        d.unit_id,
        d.life,
        d.team,
        d.ally_team,
        d.x,
        d.z,
        d.unit_kind,
        d.is_static,
        d.is_extractor,
        d.value,
        case
            when d.by_team >= 0 then d.by_team
            else fk.killer_team
        end as killer_team
    from destroyed_finished as d
    left join fallback_killer as fk using (death_order)
)
select
    r.*,
    kt.ally_team as killer_ally
from resolved as r
join teams as kt on kt.team = r.killer_team
where kt.ally_team <> r.ally_team;

create or replace temp table fight_hurt_events as
with static_structures as (
    select
        sp.team,
        sp.x,
        sp.z,
        sp.first_frame,
        sp.until_frame
    from standing_spans as sp
    join unit_meta as um using (unit_def)
    where um.is_static
),
raw_hurt as (
    select
        h.frame,
        0 as source_rank,
        h.hit_order as source_order,
        h.team,
        h.x::double as x,
        h.z::double as z,
        um.kind as unit_kind,
        um.is_static,
        um.is_fighter,
        case
            when att_um.domain in ('land', 'air', 'sea') then att_um.domain
            else 'other'
        end as hit_domain,
        coalesce(h.damage, 0.0)::double as hit_damage,
        (h.damage is not null and not isfinite(h.damage::double)) as bad_damage
    from fight_hits as h
    join teams as vt on vt.team = h.team
    join teams as att on att.team = h.by_team
    join unit_meta as um on um.unit_def = h.unit_def
    left join unit_meta as att_um on att_um.unit_def = h.by_def
    where vt.ally_team <> att.ally_team
    union all
    select
        d.frame,
        1 as source_rank,
        d.death_order as source_order,
        d.team,
        d.x::double as x,
        d.z::double as z,
        d.unit_kind,
        d.is_static,
        false as is_fighter,
        null as hit_domain,
        0.0 as hit_damage,
        false as bad_damage
    from enemy_deaths as d
)
select
    r.frame,
    r.source_rank,
    r.source_order,
    r.team,
    r.x,
    r.z,
    r.hit_domain,
    r.hit_damage,
    r.bad_damage,
    case
        when r.unit_kind = 'commander' then 'commander'
        when r.unit_kind in (
            'extractor', 'energy', 'converter', 'factory', 'turret', 'builder', 'structure'
        ) then 'economy'
        when r.unit_kind in ('fighter', 'scout', 'defence') then
            case
                when exists (
                    select 1
                    from static_structures as s
                    where s.team = r.team
                      and s.first_frame <= r.frame
                      and s.until_frame > r.frame
                      and (r.x - s.x) * (r.x - s.x) + (r.z - s.z) * (r.z - s.z)
                          <= getvariable('structure_proximity_radius_sq')
                ) then 'front'
                else 'away'
            end
        else null
    end as hurt_kind
from raw_hurt as r
where case
    when r.unit_kind = 'commander' then 'commander'
    when r.unit_kind in (
        'extractor', 'energy', 'converter', 'factory', 'turret', 'builder', 'structure'
    ) then 'economy'
    when r.unit_kind in ('fighter', 'scout', 'defence') then 'front'
    else null
end is not null
order by r.frame asc, r.source_rank asc, r.source_order asc;
