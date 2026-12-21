-- An order on the first frame uses the preceding frame's contacts.
create or replace temp table boundary_vision as
select c.record from contacts c join history h on h.key=c.record.key
where c.record.fromTick<first_tick() and c.record.toTick>=first_tick()
    and coalesce(h.until_frame,last_tick()+1)>=first_tick()
    and (c.record.toTick=first_tick() or h.until_frame=first_tick());

create or replace temp table earlier_sight as
select h.key,max(c.record.toTick)-1 as last_seen
from contacts c join history h on h.key=c.record.key
where not h.moves and c.record.sense='los' and c.record.toTick<=first_tick()
group by h.key;

-- As in the army's remembered view, wait until the team's coverage grid
-- shows the empty square. Each hex digit holds four squares, high bit first.
create or replace temp table hidden_losses as
with lost as (
    select h.key,h.x,h.z,h.until_frame
    from history h join contacts c on h.key=c.record.key
    where not h.moves and h.until_frame<=last_tick() and c.record.sense='los'
    group by all having max(c.record.toTick)<h.until_frame
), samples as (
    select h.key,c.frame,c.los,
           (floor(h.z/c.cell)*c.columns+floor(h.x/c.cell))::integer as square
    from lost h left join coverage c on c.match_id=getvariable('clip_match')
        and c.ally_team=(select ally_team from sides where team=player())
        and c.frame>h.until_frame and c.frame<=last_tick()
)
select key,coalesce(min(frame) filter (
    square between 0 and length(los)*4-1 and
    ((instr('0123456789abcdef',lower(substr(los,square//4+1,1)))-1) >> (3-square%4)) & 1=1
),last_tick()+1) as forget
from samples group by key;

create or replace temp table earlier_units as
select record from roster_history
where record.gone<=first_tick() and (
    record.key in (select b.record.key from boundary_vision b)
    or record.key in (select key from hidden_losses where forget>=first_tick())
);
