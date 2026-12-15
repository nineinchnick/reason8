-- The moments the study counts, over the hit seconds of `02_seconds.sql` written by
-- `tools/learned_retreat_data.py` (variables `seconds_glob`, `teams_file`,
-- `games_file`). Units that die within 2 s of the moment are left out: nothing done
-- after the hit could have saved them, and they would count as staying.
--
-- "Left by position" within T seconds: the unit is alive at T and has moved at least
-- 40% of its top speed times T further from where its attacker stood, and at least
-- 20% of it closer to its own start. "Left by order": a new move, fight or patrol order
-- to a place at least 300 elmos closer to its start and 300 further from its attacker,
-- given from half a second before the moment to T after it.

create or replace view hit_seconds as
select second.*,
    game.map,
    game.split,
    team.skill,
    team.role,
    frame / 1800 as minute,
    side_army_metal + metal as with_unit_metal,
    seen_enemy_army_metal + enemy_defence_metal as seen_enemy_metal,
    case
        when seen_enemy_army_metal + enemy_defence_metal = 0 then '1 no enemy seen'
        when (side_army_metal + metal) / (seen_enemy_army_metal + enemy_defence_metal) >= 1.5
            then '2 ahead (>= 1.5x)'
        when (side_army_metal + metal) / (seen_enemy_army_metal + enemy_defence_metal) >= 0.67
            then '3 even'
        else '4 behind (< 0.67x)'
    end as balance,
    case
        when health_pct > 75 then '1 over 75%'
        when health_pct > 50 then '2 50-75%'
        when health_pct > 25 then '3 25-50%'
        else '4 25% or less'
    end as health_band,
    case
        when frame < 10 * 1800 then '1 0-10'
        when frame < 20 * 1800 then '2 10-20'
        when frame < 30 * 1800 then '3 20-30'
        else '4 30+'
    end as minute_band,
    case
        when team.skill is null then null
        when team.skill < 15 then '1 under 15'
        when team.skill < 25 then '2 15-25'
        when team.skill < 35 then '3 25-35'
        else '4 35+'
    end as skill_band,
    coalesce(away_order_after <= 90, false) as order_3s,
    coalesce(away_order_after <= 150, false) as order_5s,
    coalesce(away_order_after <= 300, false) as order_10s,
    coalesce(away_order_after <= 600, false) as order_20s,
    coalesce(away_3s >= 0.4 * speed * 3 and home_3s >= 0.2 * speed * 3, false)
        as position_3s,
    coalesce(away_5s >= 0.4 * speed * 5 and home_5s >= 0.2 * speed * 5, false)
        as position_5s,
    coalesce(away_10s >= 0.4 * speed * 10 and home_10s >= 0.2 * speed * 10, false)
        as position_10s,
    coalesce(away_20s >= 0.4 * speed * 20 and home_20s >= 0.2 * speed * 20, false)
        as position_20s,
    coalesce(first_order_after <= 150, false) as any_order_5s,
    coalesce(death_frame <= frame + 1800, false) as died_60s,
    coalesce(death_frame <= frame + 900, false) as died_30s,
    coalesce(death_frame <= frame + 60, false) as died_2s
from read_parquet(getvariable('seconds_glob')) as second
join read_parquet(getvariable('games_file')) as game using (game)
join read_parquet(getvariable('teams_file')) as team using (game, team);
