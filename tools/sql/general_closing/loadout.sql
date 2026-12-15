-- Only finished units on the two playing sides, excluding map-owned units.
select unit_def, x, z, team
from read_parquet(?)
where frame = 54000 and build_pct >= 100 and team between 0 and 15
order by unit_id;
