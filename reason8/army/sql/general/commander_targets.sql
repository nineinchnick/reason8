-- Omniscient labels only. Unit IDs can be reused after death.
create or replace temp table enemy_commander_targets as
with commanders as (
    select u.*, owner.ally_team
    from units as u
    join teams as owner using (team)
    join kinds using (unit_def)
    where kinds.class = 'commander'
), locations as (
    select d.moment, d.flips, d.columns, d.rows,
        if(p.frame >= c.from_frame, p.x, c.x) as x,
        if(p.frame >= c.from_frame, p.z, c.z) as z
    from decisions as d
    join teams as viewer using (team)
    join commanders as c on c.ally_team <> viewer.ally_team
        and c.from_frame <= d.frame and (c.until_frame is null or d.frame < c.until_frame)
    asof left join positions as p on p.unit_id = c.unit_id and p.frame <= d.frame
), cells as (
    select moment, flips, columns, rows,
        greatest(0, least(columns - 1, x // 1024)) as cx,
        greatest(0, least(rows - 1, z // 1024)) as cz
    from locations
)
select moment, if(flips & 1, columns - 1 - cx, cx) as column_index,
    if(flips & 2, rows - 1 - cz, cz) as row_index,
    count(*) / sum(count(*)) over (partition by moment) as share
from cells
group by moment, column_index, row_index;
