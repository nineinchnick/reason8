-- The moments the study counts, over the hit seconds of `02_seconds.sql` written by
-- `tools/learned_retreat_data.py` (variables `seconds_glob`, `teams_file`,
-- `games_file`). Units that die within 2 s of the moment are left out: nothing done
-- after the hit could have saved them, and they would count as staying.
--
-- "Left by position" within 10 seconds: the unit is alive at 10 s and has moved at least
-- 40% of its top speed times 10 s further from where its attacker stood, and at least
-- 20% of it closer to its own start. "Left by order": a new move, fight or patrol order
-- to a place at least 300 elmos closer to its start and 300 further from its attacker,
-- given from half a second before the moment to 10 s after it.

create or replace view hit_seconds as
select second.*,
    game.map,
    game.split,
    team.role,
    frame / 1800 as minute,
    side_army_metal + metal as with_unit_metal,
    seen_enemy_army_metal + enemy_defence_metal as seen_enemy_metal,
    coalesce(away_order_after <= 300, false) as order_10s,
    coalesce(away_10s >= 0.4 * speed * 10 and home_10s >= 0.2 * speed * 10, false)
        as position_10s,
    coalesce(death_frame <= frame + 60, false) as died_2s
from read_parquet(getvariable('seconds_glob')) as second
join read_parquet(getvariable('games_file')) as game using (game)
join read_parquet(getvariable('teams_file')) as team using (game, team);

create or replace view moments as
select *,
    home_distance / nullif(home_distance + enemy_home_distance, 0) as front,
    with_unit_metal / nullif(with_unit_metal + seen_enemy_metal, 0) as seen_balance,
    list_position(getvariable('classes'), class) as class_index,
    coalesce(death_frame > frame + 60 and death_frame <= frame + getvariable('risk_frames'),
        false) as risk
from hit_seconds
where list_contains(getvariable('classes'), class)
    and (not getvariable('require_survival') or not died_2s)
    and (getvariable('team_role') is null or role = getvariable('team_role'));

-- Parity reads every moment. Only the training split thins the much
-- more common exposed seconds. The trainer restores their weight.
create or replace view fit_moments as
select * from moments
where getvariable('fit_split') is null
    or (split = getvariable('fit_split') and not position_10s and not order_10s
        and (split <> 'train' or damage_1s_share > 0 or hash(game, frame, unit_id) % 8 = 0));
