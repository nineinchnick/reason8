"""Read the army table for training: moments, decision points and army steps with what the
team knew of both armies just before them.

    from reason8.context.army_loader import ArmyDataset, pad
    dataset = ArmyDataset("data/datasets/army_v5", "validation")
    for match_id in dataset.match_ids:
        rows = dataset.decisions(match_id)          # the decision points of the game
        game = dataset.game(match_id)               # its army over time (ArmyGame)
        views = [game.at(frame, team) for frame, team in
                 rows.select("state_frame", "player_slot").iter_rows()]
        batch = pad(views, centres=list(zip(rows["x"], rows["z"])))

The moments and their threats and gestures are ``moment_rows``, ``moment_threat_rows`` and
``moment_answer_rows`` (`reason8.army.samples` makes the samples from them).

`ArmyGame.at` gives five groups of entities as NumPy arrays (`ArmyView`): the team's own
army with each unit's current order, the allies' army, the enemy units in sight or radar,
own units and structures hurt in the last 30 s, and the enemy the team remembers from
earlier sightings. `pad` makes them arrays of shape (rows, entities) with a ``*_mask`` per
group. The entity timelines are the policy table's (`reason8.context.policy_loader`); the
manifest names it, and it is looked for next to the army table.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import polars as pl

from reason8.analysis import unit_classes as classes
from reason8.context.army import RECENT_HURT, SECOND
from reason8.context.entities import ALLY, ENEMY, OWN, GameEntities, read_timelines
from reason8.context.policy_loader import _pad_group

#: The classes, numbered as in `classes.CLASSES`; -1 for an enemy on radar only.
CLASS_INDEX = {name: index for index, name in enumerate(classes.CLASSES)}
ARMY_CLASSES = np.array([CLASS_INDEX[name] for name in classes.ARMY])
#: Whether a class is one of the army's, by its index; the last entry is for no class (-1).
IS_ARMY_CLASS = np.zeros(len(CLASS_INDEX) + 1, bool)
IS_ARMY_CLASS[ARMY_CLASSES] = True
#: A unit's current order: the command of the last step that went to it, numbered so.
ORDER_COMMANDS = ("MOVE", "FIGHT", "PATROL", "ATTACK", "UNIT_SET_TARGET", "GUARD", "STOP")
OTHER_ORDER = len(ORDER_COMMANDS)
#: A mobile enemy unit is remembered this long after it left sight and radar; a structure
#: as long as the game lasts.
REMEMBER_MOBILE = 120 * SECOND
#: The features of a threat at a decision point (`threat_features`), in this order.
THREAT_KINDS = ("sighted", "massing", "economy", "front", "away", "commander")
THREAT_FEATURES = (
    "open",
    *[f"kind_{kind}" for kind in THREAT_KINDS],
    "since_threat_s",
    "events_known",
    "since_last_event_s",
    "enemy_metal",
    "enemy_units",
    "enemy_radar",
    "own_army_units",
    "own_army_metal",
)
LIMITS = {"army": 256, "allies": 256, "enemies": 256, "hurt": 64, "remembered": 128}
#: Radar shows an enemy off its place by up to this many map units. The state export has
#: the true place, so a unit seen on radar only gets an error drawn uniformly in a disc of
#: this radius, the same for `RADAR_ERROR_FRAMES`: in the game the library's places of
#: radar blips were off by a median of 50 map units (a disc of 71) where those in sight
#: matched.
RADAR_ERROR = 72.0
RADAR_ERROR_FRAMES = 15 * SECOND


def radar_error(unit_ids: np.ndarray, frame: int) -> tuple[np.ndarray, np.ndarray]:
    """The error radar adds to the places of `unit_ids` at `frame`: drawn from a hash of
    the unit and the stretch of `RADAR_ERROR_FRAMES`, so that it is the same each time."""
    key = unit_ids.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)
    key ^= np.uint64(((frame // RADAR_ERROR_FRAMES) * 0xBF58476D1CE4E5B9) % (1 << 64))
    found = []
    for _ in range(2):
        key ^= key >> np.uint64(31)
        key *= np.uint64(0x94D049BB133111EB)
        key ^= key >> np.uint64(29)
        found.append((key >> np.uint64(11)).astype(np.float64) / float(1 << 53))
    radius = RADAR_ERROR * np.sqrt(found[0])
    angle = 2 * np.pi * found[1]
    return (radius * np.cos(angle)).astype(np.float32), (radius * np.sin(angle)).astype(np.float32)


@dataclass
class ArmyView:
    """What a team knew at a frame, one entry per entity in every array of a group.

    ``army``: the team's own finished army units: ``unit_id``, ``type``, ``class`` (index
    in `classes.CLASSES`), ``x``, ``z``, ``health`` (0..1, NaN unknown), ``place_age``
    (frames), and its current order, the last step that went to it: ``order`` (index in
    `ORDER_COMMANDS`, `OTHER_ORDER` for another, -1 for none), ``order_x``, ``order_z``
    (NaN without a place), ``order_age`` (frames since it, -1 for none), ``group`` (the
    step's group, -1).
    ``allies``: the allies' finished army units: ``unit_id``, ``type``, ``class``, ``x``,
    ``z``, ``health``.
    ``enemies``: the enemy units in the ally team's sight or radar: ``unit_id``, ``type``
    and ``class`` (the radar blip's type and -1 on radar only), ``x``, ``z``, ``health``,
    ``in_sight``, ``moves``. On radar only, only what the team knew: no health (NaN), moves
    true, the place with radar's error (`radar_error`).
    ``hurt``: the team's own units and structures hurt in the last 30 s, one entry per time
    (`reason8.analysis.army.hurt_events`): ``unit_id``, ``class``, ``x``, ``z``, ``age``
    (frames), ``lost``, ``moves``.
    ``remembered``: enemy units the ally team saw before and does not see now, at the last
    place it saw them (mobile units for `REMEMBER_MOBILE`, structures until the team sees
    the place of one destroyed since, by the coverage grid of state format 8): ``unit_id``,
    ``type`` and ``class`` (unknown, as on radar, unless once in sight), ``x``, ``z`` (with
    radar's error if last seen on radar only), ``age`` (frames since last seen), ``moves``
    (true unless once in sight).
    """

    army: dict[str, np.ndarray]
    allies: dict[str, np.ndarray]
    enemies: dict[str, np.ndarray]
    hurt: dict[str, np.ndarray]
    remembered: dict[str, np.ndarray]


class ArmyGame:
    """One game's entities, army steps and hurt events, ready to give an `ArmyView`."""

    def __init__(
        self,
        entities: GameEntities,
        steps: pl.DataFrame,
        hurt: pl.DataFrame,
        type_class: np.ndarray,
    ) -> None:
        self.entities = entities
        self.type_class = type_class
        self.radar_type = entities.unknown_type
        # whether each unit id moves (its last life's type), for the enemies of a view
        self.moves_of = dict(zip(entities.unit_id.tolist(), entities.moves.tolist(), strict=False))
        self.life_order = np.lexsort((entities.from_frame, entities.unit_id))
        self.life_key = (
            entities.unit_id[self.life_order].astype(np.int64) << 32
        ) | entities.from_frame[self.life_order].astype(np.int64)
        orders = (
            steps.select(
                "unit_ids",
                "frame",
                "command",
                "point_x",
                "point_z",
                pl.col("group_id").fill_null(-1),
            )
            .explode("unit_ids")
            .drop_nulls("unit_ids")
            .sort("unit_ids", "frame", maintain_order=True)
        )
        index = {name: position for position, name in enumerate(ORDER_COMMANDS)}
        self.order_key = (orders["unit_ids"].to_numpy().astype(np.int64) << 32) | orders[
            "frame"
        ].to_numpy().astype(np.int64)
        self.order_command = np.array(
            [index.get(name, OTHER_ORDER) for name in orders["command"].to_list()], np.int8
        )
        self.order_frame = orders["frame"].to_numpy().astype(np.int64)
        self.order_x = orders["point_x"].fill_null(np.nan).to_numpy().astype(np.float32)
        self.order_z = orders["point_z"].fill_null(np.nan).to_numpy().astype(np.float32)
        self.order_group = orders["group_id"].to_numpy().astype(np.int32)
        self._sight_ends: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self._sight_ended: dict[int, tuple[np.ndarray, ...]] = {}
        self._sight_first: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        hurt = hurt.sort("frame")
        self.hurt = {
            "team": hurt["team"].to_numpy().astype(np.int32),
            "frame": hurt["frame"].to_numpy().astype(np.int64),
            "unit_id": hurt["unit_id"].to_numpy().astype(np.int32),
            "class": np.array(
                [CLASS_INDEX.get(name, CLASS_INDEX[classes.OTHER]) for name in hurt["class"]],
                np.int16,
            ),
            "x": hurt["x"].to_numpy().astype(np.float32),
            "z": hurt["z"].to_numpy().astype(np.float32),
            "lost": (hurt["how"] == "lost").to_numpy(),
            "moves": hurt["moves"].to_numpy().astype(bool),
        }

    def _classes(self, types: np.ndarray) -> np.ndarray:
        found = np.full(types.size, -1, np.int16)
        known = (types >= 0) & (types < self.type_class.size) & (types != self.radar_type)
        found[known] = self.type_class[types[known]]
        return found

    def _orders(self, unit_ids: np.ndarray, frame: int) -> dict[str, np.ndarray]:
        """The last step up to `frame` that went to each unit."""
        wanted = (unit_ids.astype(np.int64) << 32) | np.int64(frame)
        found = np.searchsorted(self.order_key, wanted, side="right") - 1
        valid = found >= 0
        valid[valid] = (self.order_key[found[valid]] >> 32) == unit_ids[valid]
        at = np.maximum(found, 0)
        return {
            "order": np.where(valid, self.order_command[at], -1).astype(np.int8),
            "order_x": np.where(valid, self.order_x[at], np.nan).astype(np.float32),
            "order_z": np.where(valid, self.order_z[at], np.nan).astype(np.float32),
            "order_age": np.where(valid, frame - self.order_frame[at], -1).astype(np.int32),
            "group": np.where(valid, self.order_group[at], -1).astype(np.int32),
        }

    def _in_sight_ends(self, ally_team: int) -> tuple[np.ndarray, np.ndarray]:
        """The stretches units spent in `ally_team`'s sight (not radar) by unit and end:
        their keys (unit id << 32 | end frame), sorted and each once, and the first frame
        of the earliest stretch of each key."""
        if ally_team not in self._sight_ends:
            game = self.entities
            rows = (game.sight_ally == ally_team) & game.sight_los
            keys = (game.sight_unit[rows].astype(np.int64) << 32) | game.sight_until[rows].astype(
                np.int64
            )
            first = game.sight_from[rows]
            order = np.lexsort((first, keys))
            keys, first = keys[order], first[order]
            once = np.r_[True, keys[1:] != keys[:-1]] if keys.size else np.zeros(0, bool)
            self._sight_ends[ally_team] = (keys[once], first[once])
        return self._sight_ends[ally_team]

    def _ended_sight(self, ally_team: int) -> tuple[np.ndarray, ...]:
        """The sight lines of `ally_team` in the order they are over (begun and ended):
        the frame each is over, its unit, the latest end of the unit's lines over by then,
        and where the unit's next line is in this order (past the last without one). The
        lines over by a frame are the first of them, and of those the last of each unit is
        the one whose next line is not among them: so a view finds when each unit was last
        seen without sorting every line that ended before it."""
        if ally_team not in self._sight_ended:
            game = self.entities
            rows = game.sight_ally == ally_team
            lines = (
                pl.DataFrame(
                    {
                        "unit": game.sight_unit[rows],
                        "until": game.sight_until[rows],
                        "over": np.maximum(game.sight_from[rows], game.sight_until[rows]),
                    }
                )
                .sort("over", maintain_order=True)
                .with_row_index("at")
                .with_columns(
                    pl.col("until").cum_max().over("unit").alias("last_end"),
                    pl.col("at").shift(-1).over("unit").fill_null(pl.len()).alias("next"),
                )
            )
            self._sight_ended[ally_team] = (
                lines["over"].to_numpy(),
                lines["unit"].to_numpy(),
                lines["last_end"].to_numpy(),
                lines["next"].to_numpy().astype(np.int64),
            )
        return self._sight_ended[ally_team]

    def _first_in_sight(self, ally_team: int) -> tuple[np.ndarray, np.ndarray]:
        """The units `ally_team` ever had in sight (not radar only), sorted, and the first
        frame of each in sight."""
        if ally_team not in self._sight_first:
            game = self.entities
            rows = (game.sight_ally == ally_team) & game.sight_los
            units, first = game.sight_unit[rows], game.sight_from[rows]
            order = np.lexsort((first, units))
            units, first = units[order], first[order]
            once = np.r_[True, units[1:] != units[:-1]] if units.size else np.zeros(0, bool)
            self._sight_first[ally_team] = (units[once], first[once])
        return self._sight_first[ally_team]

    def remembered(self, frame: int, team: int) -> dict[str, np.ndarray]:
        """The enemy units the team's ally team saw before `frame` and does not see then
        (`ArmyView.remembered`)."""
        game = self.entities
        ally_team = game.teams[team]
        seen_unit, _, seen_until = game.sight_begun(ally_team, frame)
        # each unit with a line that is over, with the latest end of those, less the units
        # in sight or on radar now; by unit
        over, over_unit, last_end, following = self._ended_sight(ally_team)
        count = int(np.searchsorted(over, frame, side="right"))
        last = np.nonzero(following[:count] >= count)[0]
        unit_ids, until = over_unit[last], last_end[last]
        ended = ~game.among(unit_ids, seen_unit[seen_until > frame])
        unit_ids, until = unit_ids[ended], until[ended]
        empty = {
            "unit_id": np.zeros(0, np.int32),
            "type": np.zeros(0, np.int32),
            "class": np.zeros(0, np.int16),
            "x": np.zeros(0, np.float32),
            "z": np.zeros(0, np.float32),
            "age": np.zeros(0, np.int32),
            "moves": np.zeros(0, bool),
        }
        if unit_ids.size == 0:
            return empty
        order = np.argsort(unit_ids)
        unit_ids, until = unit_ids[order], until[order]
        # the life of each unit when it was last seen: its last row created before then
        wanted = (unit_ids.astype(np.int64) << 32) | (until.astype(np.int64) - 1)
        found = np.searchsorted(self.life_key, wanted, side="right") - 1
        keep = found >= 0
        life = self.life_order[np.maximum(found, 0)]
        keep &= game.unit_id[life] == unit_ids
        keep &= game.until_frame[life] >= until
        keep[keep] = game.ally_team[life[keep]] != ally_team
        unit_ids, until, life = unit_ids[keep], until[keep], life[keep]
        moves = game.moves[life]
        age = frame - until
        keep = ~moves | (age <= REMEMBER_MOBILE)
        # a structure destroyed since is gone once the team sees its place again
        dead = ~moves & (game.until_frame[life] <= frame)
        if dead.any():
            seen_again = game.sighted_since(
                ally_team,
                game.unit_x[life[dead]],
                game.unit_z[life[dead]],
                game.until_frame[life[dead]],
                frame,
            )
            keep[np.nonzero(dead)[0][seen_again]] = False
        unit_ids, until, life, moves, age = (
            unit_ids[keep],
            until[keep],
            life[keep],
            moves[keep],
            age[keep],
        )
        # once in sight: the unit's first line in sight had begun by the frame
        sighted, first_sighted = self._first_in_sight(ally_team)
        in_sight = np.zeros(unit_ids.size, bool)
        if sighted.size:
            at = np.minimum(np.searchsorted(sighted, unit_ids), sighted.size - 1)
            in_sight = (sighted[at] == unit_ids) & (first_sighted[at] <= frame)
        # whether the stretch that ended last was in sight, not on radar only: a stretch
        # in sight of that unit and end that had begun by the frame
        ends, began = self._in_sight_ends(ally_team)
        wanted = (unit_ids.astype(np.int64) << 32) | until.astype(np.int64)
        last_in_sight = np.zeros(unit_ids.size, bool)
        if ends.size:
            at = np.minimum(np.searchsorted(ends, wanted), ends.size - 1)
            last_in_sight = (ends[at] == wanted) & (began[at] <= frame)
        types = np.where(in_sight, game.unit_type[life], self.radar_type).astype(np.int32)
        x, z = game.unit_x[life].copy(), game.unit_z[life].copy()
        if moves.any():
            found = game.track(unit_ids[moves], until[moves], game.from_frame[life[moves]])
            valid = found["found"]
            mx, mz = x[moves], z[moves]
            mx[valid], mz[valid] = found["x"][valid], found["z"][valid]
            x[moves], z[moves] = mx, mz
        # last seen on radar only: where radar showed it; never in sight: not known to move
        error_x, error_z = radar_error(unit_ids, frame)
        x = np.where(last_in_sight, x, x + error_x)
        z = np.where(last_in_sight, z, z + error_z)
        return {
            "unit_id": unit_ids.astype(np.int32),
            "type": types,
            "class": self._classes(types),
            "x": x.astype(np.float32),
            "z": z.astype(np.float32),
            "age": age.astype(np.int32),
            "moves": moves | ~in_sight,
        }

    def at(self, frame: int, team: int) -> ArmyView:
        """What `team` knew at `frame` (`ArmyView`)."""
        view = self.entities.units_at(frame, team)
        unit_class = self._classes(view["type"])
        army = IS_ARMY_CLASS[unit_class] & view["finished"]
        own = army & (view["side"] == OWN)
        allied = army & (view["side"] == ALLY)
        enemy = view["side"] == ENEMY

        def pick(mask: np.ndarray, names: Sequence[str]) -> dict[str, np.ndarray]:
            found = {name: view[name][mask] for name in names}
            found["class"] = unit_class[mask]
            return found

        own_units = pick(own, ("unit_id", "type", "x", "z", "health", "place_age"))
        own_units.update(self._orders(own_units["unit_id"], frame))
        enemies = pick(enemy, ("unit_id", "type", "x", "z", "health", "in_sight"))
        enemies["moves"] = np.array(
            [self.moves_of.get(int(unit), True) for unit in enemies["unit_id"]], bool
        )
        # on radar only the team knows neither health nor whether it moves, and radar
        # shows it off its place (`radar_error`)
        radar = ~enemies["in_sight"]
        enemies["health"] = np.where(radar, np.nan, enemies["health"]).astype(np.float32)
        enemies["moves"] |= radar
        error_x, error_z = radar_error(enemies["unit_id"], frame)
        enemies["x"] = np.where(radar, enemies["x"] + error_x, enemies["x"]).astype(np.float32)
        enemies["z"] = np.where(radar, enemies["z"] + error_z, enemies["z"]).astype(np.float32)
        hurt = self.hurt
        lo = np.searchsorted(hurt["frame"], frame - RECENT_HURT, side="right")
        hi = np.searchsorted(hurt["frame"], frame, side="right")
        mine = np.arange(lo, hi)[hurt["team"][lo:hi] == team]
        return ArmyView(
            army=own_units,
            allies=pick(allied, ("unit_id", "type", "x", "z", "health")),
            enemies=enemies,
            hurt={
                "unit_id": hurt["unit_id"][mine],
                "class": hurt["class"][mine],
                "x": hurt["x"][mine],
                "z": hurt["z"][mine],
                "age": (frame - hurt["frame"][mine]).astype(np.int32),
                "lost": hurt["lost"][mine],
                "moves": hurt["moves"][mine],
            },
            remembered=self.remembered(frame, team),
        )


class ArmyDataset:
    """One split of the army table (`reason8.context.army`)."""

    def __init__(
        self,
        directory: str | Path,
        split: str,
        policy_directory: str | Path | None = None,
        match_ids: Sequence[int] | None = None,
    ) -> None:
        """One split; with `match_ids`, only those games, so that a process working on a
        few games of the training split does not hold all of it."""
        self.directory = Path(directory)
        self.split = split
        manifest = json.loads((self.directory / "manifest.json").read_text())
        self.policy_directory = Path(
            policy_directory or self.directory.parent / manifest["policy_table"]["name"]
        )

        def read(table: str) -> pl.DataFrame:
            path = self.directory / table / f"{split}.parquet"
            if not path.is_file():
                return pl.DataFrame()  # a table of an earlier format
            rows = pl.scan_parquet(path)
            if match_ids is not None:
                rows = rows.filter(pl.col("match_id").is_in(list(match_ids)))
            return rows.collect()

        self.step_rows = read("steps")
        self.decision_rows = read("decisions")
        self.threat_rows = read("threats")
        self.answer_rows = read("answers")
        self.hurt_rows = read("hurt")
        self.moment_rows = read("moments")
        self.moment_threat_rows = read("moment_threats")
        self.moment_answer_rows = read("moment_answers")
        self.players = pl.read_parquet(self.directory / "players.parquet")
        self.match_ids = sorted(self.decision_rows["match_id"].unique().to_list())
        policy = self.policy_directory
        games = pl.read_parquet(policy / "games.parquet")
        self.maps = dict(zip(games["match_id"].to_list(), games["map"].to_list(), strict=True))
        self.teams: dict[int, dict[int, int]] = {}
        for match_id, team, ally_team in (
            pl.read_parquet(policy / "teams.parquet")
            .select("match_id", "team", "ally_team")
            .iter_rows()
        ):
            self.teams.setdefault(match_id, {})[team] = ally_team
        self.spots = pl.read_parquet(policy / "metal_spots.parquet")
        types = pl.read_parquet(policy / "unit_types.parquet").sort("type")
        self.vocabulary = types["unit_def"].to_list()
        self.extractors = types.filter("extractor")["unit_def"].to_list()
        unit_class = dict(
            pl.read_parquet(self.directory / "unit_classes.parquet")
            .select("unit_def", "class")
            .iter_rows()
        )
        self.type_class = np.array(
            [CLASS_INDEX[unit_class.get(name, classes.OTHER)] for name in self.vocabulary],
            np.int16,
        )
        self.game = lru_cache(maxsize=4)(self._game)

    def steps(self, match_id: int) -> pl.DataFrame:
        """The army steps of one game, by player and step."""
        return self.step_rows.filter(pl.col("match_id") == match_id)

    def decisions(self, match_id: int) -> pl.DataFrame:
        """The decision points of one game, by player and decision."""
        return self.decision_rows.filter(pl.col("match_id") == match_id)

    def threats(self, match_id: int) -> pl.DataFrame:
        return self.threat_rows.filter(pl.col("match_id") == match_id)

    def answers(self, match_id: int) -> pl.DataFrame:
        return self.answer_rows.filter(pl.col("match_id") == match_id)

    def _game(self, match_id: int) -> ArmyGame:
        entities = GameEntities(
            read_timelines(self.policy_directory, self.split, match_id),
            self.teams[match_id],
            self.spots.filter(pl.col("map") == self.maps[match_id]),
            self.vocabulary,
            self.extractors,
        )
        return ArmyGame(
            entities,
            self.steps(match_id),
            self.hurt_rows.filter(pl.col("match_id") == match_id),
            self.type_class,
        )


def pad(
    views: Sequence[ArmyView],
    centres: Sequence[tuple[float, float] | None] | None = None,
    limits: dict[str, int | None] | None = None,
) -> dict[str, np.ndarray]:
    """The groups of `views` as arrays of shape (rows, entities), padded with zeros, with a
    boolean ``<group>_mask``. A group longer than its limit (`LIMITS`, None: no limit)
    keeps the entities nearest to the row's centre (e.g. the threat's place)."""
    if not views:
        raise ValueError("no views to pad")
    limits = {**LIMITS, **(limits or {})}
    centres = list(centres) if centres is not None else [None] * len(views)
    found: dict[str, np.ndarray] = {}
    for group in ("army", "allies", "enemies", "hurt", "remembered"):
        found.update(
            _pad_group([getattr(view, group) for view in views], centres, limits[group], group)
        )
    return found
