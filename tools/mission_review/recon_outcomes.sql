select case when sampled='frame_end' and damage_frames=30 and attackers='last_attacker'
    then true else error('Unsupported replay damage clock or source') end from game;

create or replace temp table recon_windows as
select number,m.start as first_frame,m.end as last_frame,m.units
from unnest(getvariable('recon_missions')) with ordinality as marks(m,number);

create or replace temp table recon_members as
with marked as (
    select distinct number,first_frame,last_frame,unnest(units) as key from recon_windows
)
select m.*,h.unit_id,h.unit_def,h.from_frame,h.until_frame
from marked m left join history h on h.key=m.key and h.side='own'
    and h.from_frame<=last_frame and coalesce(h.until_frame,last_frame)>=first_frame;

select error('Unknown participant or wrong ownership interval: ' || key)
from recon_members where unit_id is null;

with gestures as (
    select number,count(distinct gesture_seq) as orders
    from recon_members join issued using(key)
    where frame between first_frame and last_frame group by number
), deaths as (
    select number,count(distinct key) as deaths
    from recon_members m join events e using(unit_id,unit_def)
    where e.kind='destroyed' and e.team=player() and e.frame=m.until_frame
        and e.frame between first_frame and last_frame group by number
), damage as (
    -- Only whole (frame-30,frame] reports within one mission and ownership.
    select number,
        sum(d.damage) filter(t.economy) as economy,
        sum(d.damage) filter(t.wind) as wind,
        sum(d.damage) filter(t.extractor) as extractor,
        sum(d.damage) filter(t.unit_def is null) as unclassified
    from recon_members m join unit_damage d on d.attacker=m.unit_id
        and d.attacker_team=player() and d.attacker_def=m.unit_def
        and d.frame-30>=m.from_frame and d.frame<coalesce(m.until_frame,d.frame+1)
        and d.frame-30>=first_frame-1 and d.frame<=last_frame
    join sides s on s.team=d.team and s.ally_team<>(select ally_team from sides where team=player())
    left join recon_types t on t.unit_def=d.unit_def
    -- Reports retain the first victim's team and type even if its ID changes hands.
    anti join events e on e.unit_id=d.unit_id and e.kind in ('given','created')
        and e.frame>d.frame-30 and e.frame<=d.frame
    where d.damage>0 and d.frame%30=0 group by number
), seen as (
    -- A transfer changes the ownership key. Only creation starts a new life.
    select h.key,h.unit_def,h.x,h.z,h.moves,
           greatest(h.from_frame,c.record.fromTick) as frame,
           least(c.record.toTick,h.until_frame) as gone
    from contacts c join history h on h.key=c.record.key
    asof left join (select unit_id,frame from events where kind='created') b
        on b.unit_id=h.unit_id and b.frame<=h.from_frame
    where c.record.sense='los'
    qualify row_number() over(
        partition by h.unit_id,b.frame order by greatest(h.from_frame,c.record.fromTick),h.key,gone
    )=1
), positions as (
    select record.key as key,pt[1] as tick,pt[2] as x,pt[3] as z
    from tracks,unnest(record.path) as u(pt)
), nearby as (
    -- Compare positions at the first one-second sample after contact.
    -- Ignore already hidden units. Allies and terrain prevent causal credit.
    select m.number,s.key,
           bool_or((p.x-if(s.moves,e.x,s.x))**2+(p.z-if(s.moves,e.z,s.z))**2<=t.sight**2) as in_range
    from recon_members m join types t on t.unit_def=m.unit_def and t.class='scout' and t.range>0
    join history h on h.key=m.key
    join positions p on p.key=m.key and p.tick>=h.finished_frame
    join seen s on s.frame between m.first_frame and m.last_frame
        and p.tick between s.frame and least(s.frame+29,m.last_frame) and p.tick<s.gone
    left join positions e on e.key=s.key and e.tick=p.tick
    group by m.number,s.key
), discoveries as (
    select s.key,s.frame,t.*,min(s.frame) filter(t.mobile_t2) over () as first_t2,
           min(s.frame) filter(t.mobile_t3) over () as first_t3
    from seen s left join recon_types t using(unit_def)
)
select {
    personal_orders:coalesce(g.orders,0),
    participant_deaths:coalesce(d.deaths,0),
    economy_damage:round(coalesce(a.economy,0),1),
    wind_damage:round(coalesce(a.wind,0),1),
    extractor_damage:round(coalesce(a.extractor,0),1),
    unclassified_damage:round(coalesce(a.unclassified,0),1),
    team_new_enemies:count(frame),
    team_new_positions_checked:count(in_range),
    team_new_in_scout_range:count(*) filter(in_range),
    team_new_unknown:count(frame) filter(unit_def is null),
    team_new_aa:count(*) filter(aa),
    team_new_antinukes:count(*) filter(antinuke),
    team_new_factories:count(*) filter(factory),
    team_first_mobile_t2_frame:min(frame) filter(frame=first_t2),
    team_first_mobile_t3_frame:min(frame) filter(frame=first_t3)
}
from recon_windows w left join gestures g using(number)
left join deaths d using(number) left join damage a using(number)
left join discoveries on frame between first_frame and last_frame
left join nearby on nearby.number=w.number and nearby.key=discoveries.key
group by w.number,g.orders,d.deaths,a.economy,a.wind,a.extractor,a.unclassified
order by w.number;
