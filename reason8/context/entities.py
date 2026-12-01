"""The entities of a game over time, stored once per game, and the set of them at a frame.

A policy that reads the game one unit at a time needs, for every order, the units,
features and metal spots that existed just before it. Stored per order, that is tens of
thousands of entities for each of the thousands of orders of a game; stored as timelines,
each entity is written once with when it existed, and a loader takes the set at any frame
(``docs/research/policy-table.md`` measures both). The timelines of a game, from its state
tables (`reason8.headless.tables`):

``units``
    one row per unit and owner: type (today's name), team, where it was created, when it
    was created, finished and ended (destroyed or given away; null while it lasts), and
    whether its type moves. A unit given to another team gets a new row from that frame.
``places``
    where units that move or are being built were, with their health and build progress:
    the snapshots (every ``snapshot_frames``, 5 s) and the unit lines that have a place
    (created, finished, idle, given, destroyed; health unknown there). A structure stays
    where it was created; finished structures are in no snapshot, so their health is
    unknown.
``features``
    the reclaimable features: type, place, when they appeared and went, their metal and
    energy when they appeared, and the unit a wreck can be resurrected as; ``reclaim``
    the metal and energy taken from them, per stretch of reclaiming.
``sight``
    when each unit was in an ally team's sight (``los``) or radar: one row per stretch,
    from its entering to its leaving (null: until its end or the end of the state).
``work``
    what each builder worked on from when (`reason8.headless.tables.WORK_TASKS`).

`timelines()` makes them from a chunk of games' state tables; `GameEntities` holds one
game's and gives the entities a team had at a frame (`GameEntities.at`): its own and its
allies' units, the enemy units in its sight or radar (a unit on radar only has no type), the
features, and the metal spots with who has an extractor on them.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from reason8.game.metal_spots import METAL_SQUARE
from reason8.game.versions import UNIT_RENAMES, current_unit_name
from reason8.headless.tables import SENSES, WORK_TASKS

#: An extractor within this of a spot's middle is on it: spots are at least 167 map units
#: apart on the sample's maps, and players' extractors are within 64 of their spot.
SPOT_RADIUS = 5 * METAL_SQUARE
NEVER = np.iinfo(np.int32).max

# sides of a unit seen from a team (`GameEntities.at`)
OWN, ALLY, ENEMY = 0, 1, 2
SIDES = ("own", "ally", "enemy")
# who has a metal spot
FREE, TAKEN_OWN, TAKEN_ALLY, TAKEN_ENEMY = 0, 1, 2, 3
SPOT_STATES = ("free", "own", "ally", "enemy")
#: The type of an enemy unit seen on radar only.
RADAR_BLIP = "<radar>"

UNIT_SCHEMA = {
    "match_id": pl.Int64,
    "unit_id": pl.Int32,
    "unit_def": pl.String,  # today's name
    "team": pl.Int16,
    "x": pl.Int16,  # where it was created
    "z": pl.Int16,
    "from_frame": pl.Int32,  # created, or given to this team
    "finished_frame": pl.Int32,  # null: never finished
    "until_frame": pl.Int32,  # destroyed or given away; null: still there at the end
    "moves": pl.Boolean,
}
PLACE_SCHEMA = {
    "match_id": pl.Int64,
    "unit_id": pl.Int32,
    "frame": pl.Int32,
    "x": pl.Int16,
    "z": pl.Int16,
    "health_pct": pl.Int16,  # null: not known at this line
    "build_pct": pl.Int16,
}
FEATURE_SCHEMA = {
    "match_id": pl.Int64,
    "feature_id": pl.Int32,
    "feature_def": pl.String,
    "x": pl.Int16,
    "z": pl.Int16,
    "created_frame": pl.Int32,
    "destroyed_frame": pl.Int32,  # null: still there at the end
    "metal": pl.Float32,
    "energy": pl.Float32,
    "resurrect_as": pl.String,  # today's name; null: not a wreck
}
RECLAIM_SCHEMA = {
    "match_id": pl.Int64,
    "feature_id": pl.Int32,
    "team": pl.Int16,
    "from_frame": pl.Int32,
    "frame": pl.Int32,  # the end of the stretch
    "metal": pl.Float32,
    "energy": pl.Float32,
}
SIGHT_SCHEMA = {
    "match_id": pl.Int64,
    "unit_id": pl.Int32,
    "ally_team": pl.Int16,
    "sense": pl.Enum(SENSES),
    "from_frame": pl.Int32,
    "until_frame": pl.Int32,  # null: until the unit's end or the end of the state
}
WORK_SCHEMA = {
    "match_id": pl.Int64,
    "unit_id": pl.Int32,
    "frame": pl.Int32,
    "task": pl.Enum(WORK_TASKS),
    "target_unit": pl.Int32,
    "target_feature": pl.Int32,
}
TIMELINES = {
    "units": UNIT_SCHEMA,
    "places": PLACE_SCHEMA,
    "features": FEATURE_SCHEMA,
    "reclaim": RECLAIM_SCHEMA,
    "sight": SIGHT_SCHEMA,
    "work": WORK_SCHEMA,
}


def _today(column: str) -> pl.Expr:
    return pl.col(column).cast(pl.String).replace({u: current_unit_name(u) for u in UNIT_RENAMES})


def unit_rows(events: pl.DataFrame, moving: pl.DataFrame) -> pl.DataFrame:
    """The ``units`` timeline (`UNIT_SCHEMA`, without ``match_id``) of the ``events`` of
    some games (with ``replay``), in the order they were written. `moving` has ``replay``,
    ``unit_def`` (as in the events) and ``moves``."""
    unit = ["replay", "unit_id"]
    kind = pl.col("kind").cast(pl.String)
    lines = (
        events.lazy()
        .with_row_index("_order")
        .with_columns(pl.col("replay").cast(pl.String), kind.alias("kind"))
        .filter(pl.col("kind").is_in(["created", "finished", "given", "destroyed"]))
        .with_columns(
            (pl.col("kind") == "created").cast(pl.Int32).cum_sum().over(unit).alias("life")
        )
        .filter(pl.col("life") > 0)
    )
    life = [*unit, "life"]
    created = lines.filter(pl.col("kind") == "created").select(
        *life, pl.col("unit_def").cast(pl.String), "x", "z"
    )
    finished = (
        lines.filter(pl.col("kind") == "finished")
        .group_by(life)
        .agg(pl.col("frame").min().alias("finished_frame"))
    )
    destroyed = (
        lines.filter(pl.col("kind") == "destroyed")
        .group_by(life)
        .agg(pl.col("frame").min().alias("destroyed_frame"))
    )
    segments = (
        lines.filter(pl.col("kind").is_in(["created", "given"]))
        .sort("_order")
        .select(*life, pl.col("frame").alias("from_frame"), "team", "_order")
        .with_columns(pl.col("from_frame").shift(-1).over(life).alias("_next"))
    )
    return (
        segments.join(created, on=life, how="left")
        .join(finished, on=life, how="left")
        .join(destroyed, on=life, how="left")
        .with_columns(pl.coalesce("_next", "destroyed_frame").alias("until_frame"))
        .join(moving.lazy(), on=["replay", "unit_def"], how="left")
        .sort("_order")
        .select(
            "replay",
            "unit_id",
            _today("unit_def").alias("unit_def"),
            pl.col("team").cast(pl.Int16),
            pl.col("x").cast(pl.Int16),
            pl.col("z").cast(pl.Int16),
            pl.col("from_frame").cast(pl.Int32),
            pl.col("finished_frame").cast(pl.Int32),
            pl.col("until_frame").cast(pl.Int32),
            pl.col("moves").fill_null(True),
        )
        .collect()
    )


def place_rows(events: pl.DataFrame, snapshots: pl.DataFrame, units: pl.DataFrame) -> pl.DataFrame:
    """The ``places`` timeline of the units that move (`units` from `unit_rows`), and of the
    structures while they are built, from the unit lines with a place and the snapshots."""
    columns = ["replay", "unit_id", "frame", "x", "z"]
    moving = units.filter(pl.col("moves")).select("replay", "unit_id").unique()
    lines = (
        events.filter(pl.col("x").is_not_null())
        .select(*columns)
        .with_columns(
            pl.lit(None, dtype=pl.Int16).alias("health_pct"),
            pl.lit(None, dtype=pl.Int16).alias("build_pct"),
        )
    )
    shots = snapshots.select(*columns, "health_pct", "build_pct")
    both = pl.concat(
        [
            part.with_columns(
                pl.col("replay").cast(pl.String),
                pl.col("unit_id").cast(pl.Int32),
                pl.col("frame").cast(pl.Int32),
                pl.col("x").cast(pl.Int16),
                pl.col("z").cast(pl.Int16),
                pl.col("health_pct").cast(pl.Int16),
                pl.col("build_pct").cast(pl.Int16),
            )
            for part in (shots, lines)
        ]
    )
    # the snapshot first: it has health and build progress
    return (
        both.join(moving, on=["replay", "unit_id"], how="semi")
        .unique(["replay", "unit_id", "frame"], keep="first", maintain_order=True)
        .sort("replay", "unit_id", "frame")
    )


def sight_rows(visibility: pl.DataFrame) -> pl.DataFrame:
    """The ``sight`` timeline: the stretches each unit spent in each ally team's sight and
    radar, from the ``visibility`` lines (entering and leaving)."""
    key = ["replay", "unit_id", "ally_team", "sense"]
    lines = visibility.with_columns(pl.col("replay").cast(pl.String)).sort(*key, "frame")
    stretch = (~pl.col("entered")).shift(1, fill_value=True).over(key) & pl.col("entered")
    return (
        lines.with_columns(stretch.cum_sum().over(key).alias("_stretch"))
        .group_by(*key, "_stretch")
        .agg(
            pl.col("frame").filter(pl.col("entered")).min().alias("from_frame"),
            pl.col("frame").filter(~pl.col("entered")).max().alias("until_frame"),
        )
        .filter(pl.col("from_frame").is_not_null())
        .select(
            "replay",
            pl.col("unit_id").cast(pl.Int32),
            pl.col("ally_team").cast(pl.Int16),
            "sense",
            pl.col("from_frame").cast(pl.Int32),
            pl.col("until_frame").cast(pl.Int32),
        )
        .sort("replay", "unit_id", "from_frame")
    )


def feature_rows(features: pl.DataFrame) -> pl.DataFrame:
    """The ``features`` timeline from the state's ``features`` table."""
    return features.select(
        pl.col("replay").cast(pl.String),
        pl.col("feature_id").cast(pl.Int32),
        pl.col("feature_def").cast(pl.String),
        pl.col("x").cast(pl.Int16),
        pl.col("z").cast(pl.Int16),
        pl.col("created_frame").cast(pl.Int32),
        pl.col("destroyed_frame").cast(pl.Int32),
        pl.col("metal").cast(pl.Float32),
        pl.col("energy").cast(pl.Float32),
        _today("resurrect_as").alias("resurrect_as"),
    )


def timelines(
    events: pl.DataFrame,
    snapshots: pl.DataFrame,
    features: pl.DataFrame,
    reclaim: pl.DataFrame,
    visibility: pl.DataFrame,
    work: pl.DataFrame,
    moving: pl.DataFrame,
    match_ids: pl.DataFrame,
) -> dict[str, pl.DataFrame]:
    """The timelines (`TIMELINES`) of a chunk of games from their state tables. `moving`
    says which unit types move (``replay``, ``unit_def``, ``moves``), `match_ids` gives each
    ``replay`` its ``match_id``."""
    units = unit_rows(events, moving)
    found = {
        "units": units,
        "places": place_rows(events, snapshots, units),
        "features": feature_rows(features),
        "reclaim": reclaim.with_columns(pl.col("replay").cast(pl.String)),
        "sight": sight_rows(visibility),
        "work": work.with_columns(pl.col("replay").cast(pl.String)),
    }
    ids = match_ids.select(pl.col("replay").cast(pl.String), pl.col("match_id").cast(pl.Int64))
    return {
        name: frame.join(ids, on="replay").select(list(TIMELINES[name])).cast(TIMELINES[name])  # type: ignore[arg-type]
        for name, frame in found.items()
    }


def game_timelines(found: Mapping[str, pl.DataFrame], match_id: int = 0) -> dict[str, pl.DataFrame]:
    """The timelines of one game from all its state tables (`reason8.headless.tables.
    read_game`), as `match_id`."""
    rows = found["game"]
    moving = (
        rows.select("replay", "unit_defs")
        .explode("unit_defs")
        .unnest("unit_defs")
        .select("replay", pl.col("name").alias("unit_def"), (~pl.col("static")).alias("moves"))
    )
    return timelines(
        found["events"],
        found["units"],
        found["features"],
        found["reclaim"],
        found["visibility"],
        found["work"],
        moving,
        pl.DataFrame({"replay": [rows["replay"][0]], "match_id": [match_id]}),
    )


def read_timelines(directory: Path, split: str, match_id: int) -> dict[str, pl.DataFrame]:
    """The timelines of one game of a split of a policy table (`directory`), each sorted
    file filtered to the game; a timeline the table lacks is empty."""
    found = {}
    for name, schema in TIMELINES.items():
        path = directory / "timelines" / name / f"{split}.parquet"
        found[name] = (
            pl.scan_parquet(path).filter(pl.col("match_id") == match_id).collect()
            if path.is_file()
            else pl.DataFrame(schema=schema)
        )
    return found


# --- one game at a frame


def _array(frame: pl.DataFrame, column: str, dtype, fill) -> np.ndarray:
    return frame[column].fill_null(fill).to_numpy().astype(dtype, copy=False)


@dataclass
class TeamView:
    """The entities a team had at a frame. Every array of a group has one entry per entity.

    ``units``: ``unit_id``, ``type`` (index in the vocabulary, the radar blip's for an
    enemy on radar only), ``side`` (`OWN`, `ALLY`, `ENEMY`), ``x``, ``z``, ``health``
    (0..1, NaN when not known), ``build`` (0..1, as of the last snapshot), ``finished``,
    ``in_sight`` (an enemy in sight, not
    radar only; true for the team's own), ``place_age`` (frames since its place was
    seen), ``task`` (index in `WORK_TASKS` of what a builder worked on, -1 for units
    without work lines).
    ``features``: ``feature_id``, ``x``, ``z``, ``metal``, ``energy`` (left, as far as the
    reclaim lines tell), ``wreck_of`` (type index, -1 for features that are not wrecks).
    ``spots``: ``spot``, ``x``, ``z``, ``metal``, ``state`` (`SPOT_STATES`: whose
    extractor is on it, an enemy's only once the team has seen it).
    """

    units: dict[str, np.ndarray]
    features: dict[str, np.ndarray]
    spots: dict[str, np.ndarray]


class GameEntities:
    """The timelines of one game, ready to give the entities at any frame.

    `tables` are the game's rows of each timeline (`TIMELINES`), `teams` maps every team of
    the game to its ally team, `spots` the map's metal spots (``spot``, ``x``, ``z``,
    ``metal``), `vocabulary` the unit types by index, `extractors` the types that extract
    metal."""

    def __init__(
        self,
        tables: Mapping[str, pl.DataFrame],
        teams: Mapping[int, int],
        spots: pl.DataFrame,
        vocabulary: Sequence[str],
        extractors: Sequence[str],
    ) -> None:
        self.index = {name: position for position, name in enumerate(vocabulary)}
        unknown = self.index.get(RADAR_BLIP, len(vocabulary))
        self.unknown_type = unknown

        def types(column: pl.Series) -> np.ndarray:
            return np.array(
                [self.index.get(name, unknown) if name else -1 for name in column.to_list()],
                dtype=np.int32,
            )

        units = tables["units"]
        self.unit_id = _array(units, "unit_id", np.int32, -1)
        self.unit_type = types(units["unit_def"])
        self.team = _array(units, "team", np.int32, -1)
        self.ally_team = np.array([teams.get(team, -1) for team in self.team], dtype=np.int32)
        self.unit_x = _array(units, "x", np.float32, 0)
        self.unit_z = _array(units, "z", np.float32, 0)
        self.from_frame = _array(units, "from_frame", np.int32, 0)
        self.finished_frame = _array(units, "finished_frame", np.int32, NEVER)
        self.until_frame = _array(units, "until_frame", np.int32, NEVER)
        self.moves = _array(units, "moves", bool, True)
        extractor_types = {self.index[name] for name in extractors if name in self.index}
        self.is_extractor = np.isin(self.unit_type, list(extractor_types))

        places = tables["places"].sort("unit_id", "frame")
        self.place_key = (places["unit_id"].to_numpy().astype(np.int64) << 32) | places[
            "frame"
        ].to_numpy().astype(np.int64)
        self.place_x = _array(places, "x", np.float32, 0)
        self.place_z = _array(places, "z", np.float32, 0)
        self.place_health = _array(places, "health_pct", np.float32, np.nan) / 100
        self.place_build = _array(places, "build_pct", np.float32, np.nan) / 100
        self.place_frame = places["frame"].to_numpy().astype(np.int32)
        # the last snapshot with health, for each place line (lines have none)
        has_health = ~np.isnan(self.place_health)
        last = np.where(has_health, np.arange(len(has_health)), -1)
        np.maximum.accumulate(last, out=last)
        same_unit = last >= 0
        same_unit[same_unit] = (
            (places["unit_id"].to_numpy()[last[same_unit]])
            == (places["unit_id"].to_numpy()[same_unit])
        )
        self.place_last_health = np.where(same_unit, last, -1)

        sight = tables["sight"]
        self.sight_unit = _array(sight, "unit_id", np.int32, -1)
        self.sight_ally = _array(sight, "ally_team", np.int32, -1)
        self.sight_los = (sight["sense"].cast(pl.String) == "los").to_numpy()
        self.sight_from = _array(sight, "from_frame", np.int32, 0)
        self.sight_until = _array(sight, "until_frame", np.int32, NEVER)

        features = tables["features"]
        self.feature_id = _array(features, "feature_id", np.int32, -1)
        self.feature_x = _array(features, "x", np.float32, 0)
        self.feature_z = _array(features, "z", np.float32, 0)
        self.feature_from = _array(features, "created_frame", np.int32, 0)
        self.feature_until = _array(features, "destroyed_frame", np.int32, NEVER)
        self.feature_metal = _array(features, "metal", np.float32, 0)
        self.feature_energy = _array(features, "energy", np.float32, 0)
        self.feature_wreck_of = types(features["resurrect_as"])
        reclaim = tables["reclaim"].sort("frame")
        self.reclaim_feature = _array(reclaim, "feature_id", np.int32, -1)
        self.reclaim_frame = _array(reclaim, "frame", np.int32, 0)
        self.reclaim_metal = _array(reclaim, "metal", np.float32, 0)
        self.reclaim_energy = _array(reclaim, "energy", np.float32, 0)

        work = tables["work"].sort("unit_id", "frame")
        self.work_key = (work["unit_id"].to_numpy().astype(np.int64) << 32) | work[
            "frame"
        ].to_numpy().astype(np.int64)
        self.work_task = (
            work["task"].to_physical().to_numpy().astype(np.int8)
            if work.height
            else np.zeros(0, np.int8)
        )

        spots = spots.sort("spot")
        self.spot = _array(spots, "spot", np.int32, -1)
        self.spot_x = _array(spots, "x", np.float32, 0)
        self.spot_z = _array(spots, "z", np.float32, 0)
        self.spot_metal = _array(spots, "metal", np.float32, 0)
        self.teams = dict(teams)

    def _last(self, keys: np.ndarray, unit_ids: np.ndarray, frame: int) -> np.ndarray:
        """For each of `unit_ids`, the index of its last row in `keys` up to `frame`, or
        -1."""
        wanted = (unit_ids.astype(np.int64) << 32) | np.int64(frame)
        found = np.searchsorted(keys, wanted, side="right") - 1
        valid = found >= 0
        valid[valid] = (keys[found[valid]] >> 32) == unit_ids[valid]
        return np.where(valid, found, -1)

    def at(self, frame: int, team: int) -> TeamView:
        """What `team` had at `frame` (after that frame's events): its own and allied
        units, the enemy units in its ally team's sight or radar, the features and the
        metal spots."""
        ally_team = self.teams[team]
        alive = (self.from_frame <= frame) & (self.until_frame > frame)
        friendly = alive & (self.ally_team == ally_team)
        enemy = alive & (self.ally_team != ally_team) & (self.ally_team >= 0)

        seen = (self.sight_ally == ally_team) & (self.sight_from <= frame)
        now = seen & (self.sight_until > frame)
        in_los = np.isin(self.unit_id, self.sight_unit[now & self.sight_los])
        on_radar = np.isin(self.unit_id, self.sight_unit[now & ~self.sight_los])
        visible = enemy & (in_los | on_radar)
        chosen = friendly | visible
        index = np.nonzero(chosen)[0]
        ids = self.unit_id[index]

        x, z = self.unit_x[index].copy(), self.unit_z[index].copy()
        health = np.full(index.size, np.nan, np.float32)
        finished = self.finished_frame[index] <= frame
        # a unit being built is at 0 until its first snapshot
        build = np.where(finished, 1.0, 0.0).astype(np.float32)
        age = np.zeros(index.size, np.int32)
        # units that move, and structures being built, have places over time
        timed = self.moves[index] | (self.finished_frame[index] > frame)
        place = np.full(index.size, -1)
        place[timed] = self._last(self.place_key, ids[timed], frame)
        has = place >= 0
        x[has], z[has] = self.place_x[place[has]], self.place_z[place[has]]
        age[has] = frame - self.place_frame[place[has]]
        last_health = np.where(has, self.place_last_health[np.maximum(place, 0)], -1)
        known = last_health >= 0
        health[known] = self.place_health[last_health[known]]
        unfinished = known & ~finished
        build[unfinished] = self.place_build[last_health[unfinished]]

        side = np.where(
            self.team[index] == team, OWN, np.where(self.ally_team[index] == ally_team, ALLY, ENEMY)
        ).astype(np.int8)
        types = self.unit_type[index].copy()
        sight = np.where(side == ENEMY, in_los[index], True)
        types[(side == ENEMY) & ~sight] = self.unknown_type
        work = self._last(self.work_key, ids, frame)
        task = np.where(work >= 0, self.work_task[np.maximum(work, 0)], -1).astype(np.int8)

        features = (self.feature_from <= frame) & (self.feature_until > frame)
        feature_index = np.nonzero(features)[0]
        # what the stretches of reclaiming that ended by now took off
        taken = self.reclaim_frame <= frame
        metal = self.feature_metal[feature_index].copy()
        energy = self.feature_energy[feature_index].copy()
        if taken.any() and feature_index.size:
            order = np.argsort(self.feature_id[feature_index], kind="stable")
            sorted_ids = self.feature_id[feature_index][order]
            position = np.searchsorted(sorted_ids, self.reclaim_feature[taken])
            position = np.minimum(position, sorted_ids.size - 1)
            hit = sorted_ids[position] == self.reclaim_feature[taken]
            np.subtract.at(metal, order[position[hit]], self.reclaim_metal[taken][hit])
            np.subtract.at(energy, order[position[hit]], self.reclaim_energy[taken][hit])
        np.maximum(metal, 0, out=metal)
        np.maximum(energy, 0, out=energy)

        state = np.full(self.spot.size, FREE, np.int8)
        if self.spot.size:
            known_enemy = enemy & np.isin(self.unit_id, self.sight_unit[seen & self.sight_los])
            for owner, mask in (
                (TAKEN_ENEMY, known_enemy),
                (TAKEN_ALLY, friendly & (self.team != team)),
                (TAKEN_OWN, friendly & (self.team == team)),
            ):
                on = np.nonzero(mask & self.is_extractor)[0]
                if on.size == 0:
                    continue
                squared = (self.unit_x[on, None] - self.spot_x[None, :]) ** 2 + (
                    self.unit_z[on, None] - self.spot_z[None, :]
                ) ** 2
                state[(squared <= SPOT_RADIUS**2).any(axis=0)] = owner

        return TeamView(
            units={
                "unit_id": ids,
                "type": types,
                "side": side,
                "x": x,
                "z": z,
                "health": health,
                "build": build,
                "finished": finished,
                "in_sight": sight,
                "place_age": age,
                "task": task,
            },
            features={
                "feature_id": self.feature_id[feature_index],
                "x": self.feature_x[feature_index],
                "z": self.feature_z[feature_index],
                "metal": metal,
                "energy": energy,
                "wreck_of": self.feature_wreck_of[feature_index],
            },
            spots={
                "spot": self.spot,
                "x": self.spot_x,
                "z": self.spot_z,
                "metal": self.spot_metal,
                "state": state,
            },
        )
