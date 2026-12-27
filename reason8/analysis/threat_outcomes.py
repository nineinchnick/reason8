"""What happened at each threat to a team: what it lost and killed there, the enemy army
that came and what became of it, and how much of its own army came.

The army table (`reason8.context.army`) records it for every threat of the players'
games, and `reason8 eval fights` (`reason8.evaluation.fights`) for every threat of the
bot's: the same function measures both, so that players' fights and the bot's are
measured alike. A threat is a run of `reason8.analysis.army.threat_events` of one kind to
one team.

A threat is to one team, but its whole side fights there. ``lost_value``,
``structures_lost``, ``extractors_lost`` and ``damage_taken`` are the threatened team's own;
``ally_lost_value`` and ``ally_damage_taken`` are its side's, that team included.
``killed_value`` and ``damage_dealt`` are its side's too, so compare them with the ``ally_``
columns, never with one team's.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from reason8.analysis import army as analysis
from reason8.replays.replay import GAME_SPEED

AROUND = analysis.AROUND_THREAT
AFTER_SECONDS = 30
ARRIVE_SECONDS = 30


#: Points times places compared at once by `_compared`: 4 million pairs take 32 MB a
#: array.
PAIRS_AT_ONCE = 4_000_000
#: Pairs up to which `near_any` compares every point with every place. A threat of a whole
#: game can have thousands of events and its span a hundred thousand damage rows, a
#: billion pairs: beyond this a tree gives each point its nearest place instead.
PAIRS_COMPARED = 200_000
#: How much nearer or farther than the radius a point's nearest place must be for the
#: tree's distance to decide, as a share of the radius and the largest coordinate; the
#: tree's distances are off by a share of about 1e-15.
TREE_MARGIN = 1e-6


def _compared(x: np.ndarray, z: np.ndarray, places: np.ndarray, radius: float) -> np.ndarray:
    """Whether each point lies within `radius` of any of `places` (places, 2), every point
    compared with every place, a block of points at a time."""
    found = np.zeros(x.size, bool)
    block = max(1, PAIRS_AT_ONCE // max(1, places.shape[0]))
    for start in range(0, x.size, block):
        dx = x[start : start + block, None] - places[None, :, 0]
        dz = z[start : start + block, None] - places[None, :, 1]
        found[start : start + block] = ((dx * dx + dz * dz) <= radius * radius).any(axis=1)
    return found


def near_any(
    x: np.ndarray, z: np.ndarray, xs: np.ndarray, zs: np.ndarray, radius: float = AROUND
) -> np.ndarray:
    """Whether each point (`x`, `z`) lies within `radius` of any of the places (`xs`,
    `zs`).

    Few points and places are all compared (`_compared`). For many, a tree gives each
    point's distance to its nearest place, which decides for the points clearly inside or
    outside the radius (`TREE_MARGIN`); the points at the radius are compared with every
    place, so the answer is the one comparing all of them gives.
    """
    places = np.unique(np.stack([xs, zs], axis=1).astype(np.float64), axis=0)
    if x.size * places.shape[0] <= PAIRS_COMPARED:
        return _compared(x, z, places, radius)
    from sklearn.neighbors import KDTree

    # a place or a point that is not finite is near nothing
    places = places[np.isfinite(places).all(axis=1)]
    points = np.stack([x, z], axis=1).astype(np.float64)
    finite = np.isfinite(points).all(axis=1)
    found = np.zeros(x.size, bool)
    if places.shape[0] == 0 or not finite.any():
        return found
    distance = KDTree(places).query(points[finite], k=1, return_distance=True)[0][:, 0]
    margin = TREE_MARGIN * (radius + max(np.abs(places).max(), np.abs(points[finite]).max()))
    found[finite] = distance < radius - margin
    unsure = np.nonzero(finite)[0][np.abs(distance - radius) <= margin]
    if unsure.size:
        found[unsure] = _compared(x[unsure], z[unsure], places, radius)
    return found


DAMAGE_SCHEMA = {
    "frame": pl.Int64,
    "team": pl.Int64,
    "ally": pl.Int32,
    "by_ally": pl.Int32,
    "damage": pl.Float64,
    "x": pl.Float64,
    "z": pl.Float64,
}


def damage_places(game: analysis.Game, unit_damage: pl.DataFrame) -> pl.DataFrame:
    """The damage of state format 8 (``unit_damage``: per damaged unit, attacker and
    second) between enemies, with where the damaged unit was (`DAMAGE_SCHEMA`: ``team``
    and ``ally`` are the damaged unit's, ``by_ally`` the attacker's). Damage by an attacker
    the engine no longer knew (null or -1) counts as the enemy's, damage by Gaia's units, a
    team outside `game.teams`, as nobody's; paralysis is not damage."""
    ally = game.teams
    attacker = pl.col("attacker_team")
    unit_damage = unit_damage.filter(
        attacker.is_null() | (attacker < 0) | attacker.is_in(list(ally))
    )
    if unit_damage.height == 0:
        return pl.DataFrame(schema=DAMAGE_SCHEMA)
    teams = unit_damage["team"].to_numpy().astype(np.int64)
    own = np.array([ally.get(int(team), -1) for team in teams], np.int32)
    by = np.array(
        [
            ally.get(int(team), -2) if team is not None else -2
            for team in unit_damage["attacker_team"]
        ],
        np.int32,
    )
    frames = unit_damage["frame"].to_numpy().astype(np.int64)
    lives = game.life_at(unit_damage["unit_id"].to_numpy(), frames)
    found = lives >= 0
    x = np.full(frames.size, np.nan)
    z = np.full(frames.size, np.nan)
    x[found], z[found] = game.places(lives[found], frames[found])
    return pl.DataFrame(
        {
            "frame": frames,
            "team": teams,
            "ally": own,
            "by_ally": by,
            "damage": unit_damage["damage"].fill_null(0).to_numpy().astype(np.float64),
            "x": x,
            "z": z,
        },
        schema=DAMAGE_SCHEMA,
    ).filter(
        (pl.col("by_ally") != pl.col("ally")) & (pl.col("ally") >= 0) & pl.col("x").is_not_nan()
    )


def threat_rows(
    game: analysis.Game,
    events: pl.DataFrame,
    deaths: pl.DataFrame,
    last_frame: int,
    unit_damage: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """One row per threat of `events` (`threat_events`) with what happened at it (module
    docs). `deaths` are the game's units destroyed by the enemy (`breakdown`): frame, team,
    kind, static, lost_value, x, z and killer (team). `unit_damage` is the game's damage per
    unit and attacker (state format 8); without it ``damage_taken``,
    ``ally_damage_taken`` and ``damage_dealt`` are null."""
    ally = game.teams
    damage = damage_places(game, unit_damage) if unit_damage is not None else None
    if damage is not None:
        damage_frame = damage["frame"].to_numpy()
        damage_team = damage["team"].to_numpy()
        damage_ally = damage["ally"].to_numpy()
        damage_by = damage["by_ally"].to_numpy()
        damage_amount = damage["damage"].to_numpy()
        damage_x, damage_z = damage["x"].to_numpy(), damage["z"].to_numpy()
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
            near = near_any(death_x[index], death_z[index], xs, zs)
        index = index[near]
        own = death_team[index] == team
        side = (death_ally[index] == own_ally) & (killer_ally[index] != own_ally)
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

        # damage near the threat in the same span: to the team and to its side by the enemy,
        # and by the team's side to the enemy
        taken = ally_taken = dealt = None
        if damage is not None:
            inside = (damage_frame >= first) & (damage_frame <= until)
            spot = np.nonzero(inside)[0]
            if spot.size:
                spot = spot[near_any(damage_x[spot], damage_z[spot], xs, zs)]
            taken = float(damage_amount[spot][damage_team[spot] == team].sum())
            ally_taken = float(
                damage_amount[spot][
                    (damage_ally[spot] == own_ally) & (damage_by[spot] != own_ally)
                ].sum()
            )
            dealt = float(
                damage_amount[spot][
                    (damage_by[spot] == own_ally) & (damage_ally[spot] != own_ally)
                ].sum()
            )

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
                "ally_lost_value": float(death_value[index[side]].sum()),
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
                "damage_taken": taken,
                "ally_damage_taken": ally_taken,
                "damage_dealt": dealt,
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
    "ally_lost_value": pl.Float64,
    "killed_value": pl.Float64,
    "enemy_value": pl.Float64,
    "enemy_died_value": pl.Float64,
    "enemy_left_value": pl.Float64,
    "army_before": pl.Float64,
    "army_after": pl.Float64,
    "damage_taken": pl.Float64,
    "ally_damage_taken": pl.Float64,
    "damage_dealt": pl.Float64,
}
