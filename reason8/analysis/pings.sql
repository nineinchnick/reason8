create or replace temp table ping_players as
select replay, slot, player_id as player, team_id, ally_team_id
from read_parquet(getvariable('ping_player_files'))
where role = 'player' and replay in (select unnest(getvariable('ping_replays')));

create or replace temp table player_pings as
with points as (
    select replay, player, frame, seq, x, z, coalesce(label, '') as text, from_lua,
        max(frame) filter (coalesce(label, '') = '') over (
            partition by replay, player, x, z order by frame, seq
            rows between unbounded preceding and current row
        ) as last_click
    from read_parquet(getvariable('drawing_files'))
    where replay in (select unnest(getvariable('ping_replays')))
        and action = 'point' and frame >= 0 and frame < getvariable('ping_end_frame')
),
-- Widgets can label a blank click after another click elsewhere. Match the original
-- position before joining nearby clicks so the delayed label cannot start a new ping.
clicks as (
    select replay, player, frame, seq, x, z,
        regexp_replace(text, '^[\s\p{Z}\v\x{85}]+|[\s\p{Z}\v\x{85}]+$', '', 'g') as label,
        frame - lag(frame) over history as gap,
        sqrt((x - lag(x) over history) ^ 2 + (z - lag(z) over history) ^ 2) as moved
    from points
    where (from_lua and text <> '' and frame - last_click <= getvariable('join_frames')) is not true
    window history as (partition by replay, player order by frame, seq)
),
-- DuckDB's \b is ASCII-only. Mark Unicode word boundaries with spaces for the patterns.
joined as (
    select *,
        ' ' || regexp_replace(lower(label), '[^\p{L}\p{M}\p{Nd}\p{Pc}\x{200c}\x{200d}]+', ' ', 'g')
            || ' ' as padded
    from clicks
    join ping_players using (replay, player)
    where gap is null or gap > getvariable('join_frames') or moved > getvariable('join_radius')
)
select replay, frame, player, x, z, ally_team_id, gap, moved,
    length(label)::uinteger as chars,
    if(label = '', 0, len(string_split(label, ' ')))::uinteger as words,
    list_transform(
        list_filter(getvariable('ping_patterns'), lambda term: regexp_matches(padded, term.pattern)),
        lambda term: term.word
    ) as matched_words,
    team_id, seq
from joined;
