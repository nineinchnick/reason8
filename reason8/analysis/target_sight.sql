-- A destroyed unit can leave without a visibility exit. Keep every entry
-- so the next unit's first sighting survives even across consecutive entries.
select unit_id, ally_team, sense = 'los' as los, frame as from_frame,
       lead(frame, 1, 2147483647) over (
           partition by unit_id, ally_team, sense order by frame, sequence
       ) as until_frame
from visibility
qualify entered
order by unit_id
