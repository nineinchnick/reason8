select seq, list(unit_id order by unit_id) as unit_ids
from recipients
group by seq;
