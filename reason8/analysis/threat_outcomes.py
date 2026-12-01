"""What happened at each threat to a team: what it lost and killed there, the enemy army
that came and what became of it, and how much of its own army came.

The army table (`reason8.context.army`) records it for every threat of the players'
games, and `reason8 eval fights` (`reason8.evaluation.fights`) for every threat of the
bot's: the same function measures both, so that players' fights and the bot's are
measured alike. A threat is a run of `reason8.analysis.army.threat_events` of one kind to
one team.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from reason8.analysis import army as analysis
from reason8.replays.replay import GAME_SPEED

AROUND = analysis.AROUND_THREAT
AFTER_SECONDS = 30
ARRIVE_SECONDS = 30


def threat_rows(
    game: analysis.Game, events: pl.DataFrame, deaths: pl.DataFrame, last_frame: int
) -> pl.DataFrame:
    """One row per threat of `events` (`threat_events`) with what happened at it (module
    docs). `deaths` are the game's units destroyed by the enemy (`breakdown`): frame, team,
    kind, static, lost_value, x, z and killer (team)."""
    ally = game.teams
    death_frame = deaths["frame"].to_numpy().astype(np.int64)
    death_team = deaths["team"].to_numpy().astype(np.int64)
    death_ally = np.array([ally.get(int(team), -1) for team in death_team])
    killer_ally = np.array(
        [ally.get(int(team), -2) if team is not None else -2 for team in deaths["killer"]]
    )
    death_x = deaths["x"].to_numpy().astype(np.float64)
    death_z = deaths["z"].to_numpy().astype(np.float64)
    death_value = deaths["lost_value"].to_numpy().astype(np.float64)
    death_static = deaths["static"].fill_null(False).to_numpy()
    death_extractor = (deaths["kind"] == "extractor").fill_null(False).to_numpy()
    fighters = game.is_army & (game.life_class != analysis.classes.SCOUT)
    after = AFTER_SECONDS * GAME_SPEED
    rows = []
    for (team, kind, _), group in events.group_by("team", "kind", "run", maintain_order=True):
        team = int(team)
        own_ally = ally[team]
        frames = group["frame"].to_numpy()
        xs, zs = group["x"].to_numpy(), group["z"].to_numpy()
        first, last = int(frames[0]), int(frames[-1])
        until = min(last + after, last_frame)
        inside = (death_frame >= first) & (death_frame <= until)
        index = np.nonzero(inside)[0]
        near = np.zeros(index.size, bool)
        if index.size:
            distance = np.sqrt(
                (death_x[index, None] - xs[None, :]) ** 2
                + (death_z[index, None] - zs[None, :]) ** 2
            ).min(axis=1)
            near = distance <= AROUND
        index = index[near]
        own = death_team[index] == team
        enemy = (death_ally[index] != own_ally) & (killer_ally[index] == own_ally)
        lost = index[own]

        # the enemy army in sight at the last event, and where it was AFTER_SECONDS later
        lives, ex, ez, los = game.visible_enemies(own_ally, last)
        armed = los & fighters[lives] if lives.size else np.zeros(0, bool)
        close = armed & (np.hypot(ex - xs[-1], ez - zs[-1]) <= AROUND)
        seen = lives[close]
        died = game.life_until[seen] <= until
        later_x, later_z = game.places(seen, until) if seen.size else (np.zeros(0), np.zeros(0))
        left = ~died & (np.hypot(later_x - xs[-1], later_z - zs[-1]) > AROUND)
        seen_value = game.life_metal[seen]

        rows.append(
            {
                "team": team,
                "kind": kind,
                "first": first,
                "last": last,
                "events": int(frames.size),
                "x": float(xs[0]),
                "z": float(zs[0]),
                "lost_value": float(death_value[lost].sum()),
                "structures_lost": int(death_static[lost].sum()),
                "extractors_lost": int(death_extractor[lost].sum()),
                "killed_value": float(death_value[index[enemy]].sum()),
                "enemy_value": float(seen_value.sum()),
                "enemy_died_value": float(seen_value[died].sum()),
                "enemy_left_value": float(seen_value[left].sum()),
                "army_before": army_near(game, fighters, team, xs[0], zs[0], first),
                "army_after": army_near(
                    game,
                    fighters,
                    team,
                    xs[0],
                    zs[0],
                    min(first + ARRIVE_SECONDS * GAME_SPEED, last_frame),
                ),
            }
        )
    return pl.DataFrame(rows, schema=THREAT_SCHEMA)


def army_near(
    game: analysis.Game, fighters: np.ndarray, team: int, x: float, z: float, frame: int
) -> float:
    """The value of `team`'s finished fighters within `AROUND` of (x, z) at `frame`."""
    mine = fighters & (game.life_team == team) & game.alive(frame) & (game.life_finished <= frame)
    wanted = np.nonzero(mine)[0]
    if wanted.size == 0:
        return 0.0
    unit_x, unit_z = game.places(wanted, frame)
    close = np.hypot(unit_x - x, unit_z - z) <= AROUND
    return float(game.life_metal[wanted][close].sum())


THREAT_SCHEMA = {
    "team": pl.Int32,
    "kind": pl.String,
    "first": pl.Int64,
    "last": pl.Int64,
    "events": pl.Int32,
    "x": pl.Float64,
    "z": pl.Float64,
    "lost_value": pl.Float64,
    "structures_lost": pl.Int32,
    "extractors_lost": pl.Int32,
    "killed_value": pl.Float64,
    "enemy_value": pl.Float64,
    "enemy_died_value": pl.Float64,
    "enemy_left_value": pl.Float64,
    "army_before": pl.Float64,
    "army_after": pl.Float64,
}
