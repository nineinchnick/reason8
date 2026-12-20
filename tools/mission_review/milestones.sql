-- A raid credits one attacker across the whole strike. Its share describes
-- the victim's worst-hit category, whose loss includes other attackers too.
with covered as (
    select w.*, g.replay, p.last_frame, g.until_frame
    from windows w
    join games g using (match_id)
    join objective_players p on p.replay = g.replay and p.team = w.team
),
marks as (
    select m.*
    from objective_milestones m
    semi join covered c on c.replay = m.replay
        and m.frame <= least(c.last_tick, c.last_frame)
        and coalesce(m.end_frame, m.frame) >= c.first_tick
)
select c.match_id, {
    through: c.last_frame,
    truncated: c.last_frame < c.until_frame,
    events: coalesce(list({
        kind: m.key, 'start': m.frame, 'end': coalesce(m.end_frame, m.frame),
        victim: m.victim, side: m.side, cause: m.cause, share: m.share,
        loss: if(m.key = 'raid', victim.value, m.value),
        credit: if(m.key = 'raid', m.value, null)
    } order by m.frame, m.key, m.end_frame, m.victim) filter (m.key is not null), [])
}
from covered c
left join marks m on m.replay = c.replay and m.team = c.team
left join marks victim on m.key = 'raid' and victim.replay = m.replay
    and victim.team = m.victim and victim.frame = m.frame and victim.end_frame = m.end_frame
    and victim.side = m.side and victim.key in ('eco_strike', 'army_loss')
group by c.match_id, c.last_frame, c.until_frame;
