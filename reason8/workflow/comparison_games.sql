-- The comparison games: of each map's clean games in the sample and the stored decision
-- table, those whose rows lie between the map's 25th and 75th percentile, in the order of
-- a hash of their match id, as many as `per_map` gives the map. The policy table has as
-- many rows per game as the decision table, so the game whose policy chunk takes four
-- times the usual memory is never among them.
with
rows_per_game as (
    select match_id, count(*) as row_count
    from read_parquet(getvariable('tables'))
    group by match_id
),

candidates as (
    select
        sample.match_id,
        sample.map,
        percent_rank() over (
            partition by sample.map order by rows_per_game.row_count
        ) as rank_in_map
    from sample
    inner join rows_per_game using (match_id)
    inner join read_parquet(getvariable('clean_games')) as clean_games using (match_id)
    where clean_games.clean
),

placed as (
    select
        match_id,
        map,
        row_number() over (
            partition by map order by sha256(cast(match_id as varchar))
        ) as place
    from candidates
    where rank_in_map between 0.25 and 0.75
)

select placed.match_id
from placed
inner join per_map using (map)
where placed.place <= per_map.games
order by placed.match_id
