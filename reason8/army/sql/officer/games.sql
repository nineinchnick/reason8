select match_id, replace(replay_file_name,'.sdfz','') replay, map, split,
    least(end_frame,36000) as horizon
from read_parquet(getvariable('catalog'))
where clean and state_checked and split in ('train','validation')
qualify split='validation' or row_number() over(partition by split order by md5(match_id::varchar),match_id)<=600
order by replay;
