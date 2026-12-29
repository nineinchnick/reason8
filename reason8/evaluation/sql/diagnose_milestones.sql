-- Tech milestones and combat-only finished commander losses per side and role (in frames).
-- Credits completions to the `finished` event's team and starts to the `created` event's team.
-- Commander losses keep only enemy combat kills (finished, not reclaimed, opposing attacker
-- with non-negative/crash weapon, or unnamed destroyer with weapon >= 0 or crash -8),
-- excluding self-destructs (-10), Lua script removals (-21), same-ally kills, and other
-- negative noncombat damage codes.
-- Inputs: temp tables `life_events`, `lives`, `teams`, `unit_meta`.
create or replace temp table milestones_by_side as
select
    t.ally_team,
    min(e.frame) filter (where e.kind = 'finished' and u.is_t1_fac) as first_t1_fac_frame,
    min(e.frame) filter (
        where e.kind = 'finished' and u.is_t2plus_fac and not u.is_gantry
    ) as first_t2_fac_frame,
    min(e.frame) filter (where e.kind = 'finished' and u.is_t2_mex) as first_t2_mex_frame,
    min(e.frame) filter (where e.kind = 'finished' and u.is_fus) as first_fus_frame,
    min(e.frame) filter (where e.kind = 'finished' and u.is_afus) as first_afus_frame,
    min(e.frame) filter (where e.kind = 'created' and u.is_gantry) as first_gantry_start_frame,
    min(e.frame) filter (where e.kind = 'finished' and u.is_gantry) as first_gantry_fin_frame
from life_events as e
join teams as t using (team)
join unit_meta as u on u.unit_def = e.unit_def
where e.life > 0 and e.kind in ('created', 'finished')
group by t.ally_team;

create or replace temp table commander_losses as
select
    t.ally_team,
    t.role,
    e.frame as frame_lost
from life_events as e
join lives as l using (unit_id, life)
join unit_meta as u on u.unit_def = e.unit_def
join teams as t using (team)
left join teams as killer on killer.team = e.by_team
where e.kind = 'destroyed'
  and u.category = 'commander'
  and not e.reclaimed
  and l.finished_frame is not null
  and l.finished_frame <= e.frame
  and (
      (
          killer.team is not null
          and killer.ally_team <> t.ally_team
          and (e.weapon_def is null or e.weapon_def >= 0 or e.weapon_def = -8)
      )
      or (
          (e.by_team is null or e.by_team < 0)
          and (e.weapon_def >= 0 or e.weapon_def = -8)
      )
  )
order by e.frame, e.event_order;
