create or replace temp table pings as
select team_id::integer as team, frame::integer as frame, x::float as x, z::float as z,
    list_has_any(matched_words, getvariable('help_words')) as help
from player_pings
order by player, frame, seq;
