-- A positive report names the last attacker in the sample. It cannot prove
-- who fired each shot. Only count reports wholly inside participation.
with missions as (
    select generate_subscripts(getvariable('participation'),1) as number,
           unnest(getvariable('participation')) as participants
), members as (
    select number,unnest(participants) as member from missions
), damage as (
    select m.number,sum(d.damage) as amount
    from members m join raid_ground g on g.key=m.member.key
    join unit_damage d on d.attacker=g.unit_id and d.attacker_def=g.unit_def
        and d.attacker_team=player() and d.frame-30+1>=m.member.join and d.frame<=m.member.leave
    join types t on t.unit_def=d.unit_def and t.extractor
    join sides enemy on enemy.team=d.team
    join sides own on own.team=player() and own.ally_team<>enemy.ally_team
    where d.damage>0 group by m.number
)
select coalesce(amount,0) from missions left join damage using(number) order by number;
