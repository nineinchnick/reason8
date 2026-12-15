-- The saved draws all have BARbLimited on side 0 and Reason8 on side 1.
-- Count each starting commander once, even if a unit ID is later reused.
create temp table commanders as
with lives as (
    select u.unit_id, u.unit_def, u.team, min(e.frame) as death
    from units as u
    join kinds as k using (unit_def)
    left join events as e on e.unit_id = u.unit_id and e.unit_def = u.unit_def
        and e.kind = 'destroyed'
    where u.frame = 0 and k.class = 'commander' and u.team between 0 and 15
    group by all
)
select l.*,
    (select min(v.frame) from visibility as v
     where v.ally_team = 1 and v.sense = 'los' and v.entered
        and v.unit_id = l.unit_id and v.frame <= coalesce(l.death, 9000)) as seen,
    (select sum(d.damage) from unit_damage as d
     where d.unit_id = l.unit_id and d.unit_def = l.unit_def
        and d.attacker_team between 8 and 15 and d.frame <= coalesce(l.death, 9000)) as hurt
from lives as l;

create temp table trade as
with history as (
    select *, last_value(if(kind = 'given', null, kind) ignore nulls) over (
        partition by unit_id order by frame, file_row_number
        rows between unbounded preceding and 1 preceding
    ) as previous
    from events
    where kind in ('created', 'finished', 'destroyed', 'given')
)
select coalesce(sum(metal) filter (team < 8), 0) as enemy_loss,
    coalesce(sum(metal) filter (team >= 8), 0) as own_loss
from history join kinds using (unit_def)
where kind = 'destroyed' and not coalesce(reclaimed, false)
    and previous = 'finished' and team between 0 and 15;

select (select count(*) from units where frame = 0) as spawned,
    count(*) filter (team < 8) as enemy,
    count(*) filter (team >= 8) as own,
    count(*) filter (team < 8 and seen is not null) as sight,
    -- The first visibility events arrive at frame one.
    count(*) filter (team < 8 and seen > 1) as new_sight,
    count(*) filter (team < 8 and seen > 900) as after_decision,
    count(*) filter (team < 8 and hurt > 0) as damaged,
    count(*) filter (team < 8 and death is not null) as killed,
    count(*) filter (team < 8 and (hurt > 0 or death is not null)) as hit,
    count(*) filter (team >= 8 and death is not null) as lost,
    (select enemy_loss from trade) as enemy_loss,
    (select own_loss from trade) as own_loss
from commanders;
