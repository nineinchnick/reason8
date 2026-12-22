select unit_id,frame as born,lead(frame,1,2147483647) over (
    partition by unit_id order by frame,file_row_number
) as until_frame
from read_parquet(getvariable('events'),file_row_number=true)
where kind in ('created','finished','destroyed','given')
qualify kind in ('finished','given');
