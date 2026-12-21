with contacts as (
    select frame, unit_id, type, class, x, z, if(in_sight, 'sight', 'radar') as sense,
           0 as age from view_enemies
    union all
    select frame, unit_id, type, class, x, z, 'memory', age from view_remembered
)
select c.frame + 1, c.unit_id, c.class, c.x, c.z, c.sense, c.age,
       coalesce(t.range, 0), coalesce(t.extractor, false)
from contacts c
left join unit_types u using (type)
left join classes t using (unit_def)
order by c.frame, c.sense, c.unit_id;
