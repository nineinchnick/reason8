"""The army model's threats and inputs as the library had them in a game, checked against
the army table built from the state export and the replay of the same game.

The library logs every threat it sees and the inputs of every decision of the army model
(``ai/native/ArmyAnswers.cpp``)::

    frame 3600: threat 4 front begins at frame 3590 at 2350 4120; reaction 4.7 s
    frame 3600: threat 4 front: inputs at 2350 4120; threat 1 0 0 0 1 0 0 2.3 ...;
        base -1200 300; vector 1 4.5 0 1 3 2; army 101:52:-40:12:100:0:30:-8:2:0 ...;
        enemies ...; hurt ...; remembered ...; allies ...

(an army unit is ``id:type:dx:dz:health:order:order_dx:order_dz:order_age:group``, an
enemy ``id:type:dx:dz:health:flags``, a hurt unit ``id:class:dx:dz:age:flags``, a
remembered enemy ``id:type:dx:dz:age:flags``, an ally ``id:type:dx:dz:health``.)

`compare_game` builds what the army table would hold for the game from its state export
and replay, with the code that builds the table (`reason8.analysis.army.hurt_events`,
`threat_events`, `reason8.context.army` for the steps and the threat's size,
`reason8.context.army_loader.ArmyGame` for the entities, `reason8.army.samples
.entity_fields` for their encoding), and counts where the library's differ:

- threats, by kind: the library's and the table's, and how many of each have one of the
  same kind on the other side beginning within `THREAT_FRAMES` of it;
- for each decision, the table's threat of the same kind open at its frame: whether
  there is one, and each of the threat's features computed again at its frame, with the
  library's place of the threat and the table's;
- for each group of entities, those in both (by unit id) and each field of them.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from reason8.analysis import army as analysis
from reason8.analysis import unit_classes as classes
from reason8.army import samples
from reason8.context import army as context_army
from reason8.context import builders, entities
from reason8.context.army_loader import CLASS_INDEX, THREAT_FEATURES, THREAT_KINDS, ArmyGame
from reason8.headless import tables
from reason8.paths import data_dir
from reason8.policy.samples import _nearest, signed_log

BEGINS = re.compile(r"frame (\d+): threat (\d+) (\w+) begins at frame (\d+) at (\S+) (\S+);")
INPUTS = re.compile(
    r"frame (\d+): threat (\d+) (\w+): inputs at (\S+) (\S+); threat ([^;]*); base (\S+) (\S+); "
    r"vector (\d) (\S+)[^;]*; army([^;]*); enemies([^;]*); hurt([^;]*); remembered([^;]*); "
    r"allies(.*)$"
)
FIELDS = {
    "army": ("type", "dx", "dz", "health", "order", "order_dx", "order_dz", "order_age", "group"),
    "enemies": ("type", "dx", "dz", "health", "flags"),
    "hurt": ("class", "dx", "dz", "age", "flags"),
    "remembered": ("type", "dx", "dz", "age", "flags"),
    "allies": ("type", "dx", "dz", "health"),
}
#: A threat of the other side beginning this close in time is the same threat.
THREAT_FRAMES = 5 * context_army.SECOND
#: Places within this many map units are the same: units that move are where the last
#: snapshot saw them on both sides, but the export rounds places to whole units.
PLACE_TOLERANCE = 2
#: Ages in seconds (or units of 4 s) within this are the same: the library and the export
#: do not see a step or an event in the same frame.
AGE_TOLERANCE = 1
#: A threat's features within this share (at least of 1) are the same.
FEATURE_TOLERANCE = 0.02
SPAN = analysis.SPAN_FRAMES


def parse_group(text: str, group: str) -> dict[int, dict[str, int]]:
    """The entities of one group of an inputs line, by id (the first of an id kept)."""
    found: dict[int, dict[str, int]] = {}
    for item in text.split():
        values = [int(value) for value in item.split(":")]
        found.setdefault(values[0], dict(zip(FIELDS[group], values[1:], strict=True)))
    return found


def parse_inputs(match: re.Match) -> dict[str, Any]:
    return {
        "frame": int(match.group(1)),
        "threat": int(match.group(2)),
        "kind": match.group(3),
        "centre": (float(match.group(4)), float(match.group(5))),
        "features": [float(value) for value in match.group(6).split()],
        "base": (int(match.group(7)), int(match.group(8))),
        "has_vector": match.group(9) == "1",
        **{
            group: parse_group(match.group(11 + index), group) for index, group in enumerate(FIELDS)
        },
    }


def _unit_classes(data: Path) -> tuple[dict, dict]:
    """The unit classes of the army table (`reason8.analysis.army.load_settings`)."""
    policy = data / "datasets" / analysis.POLICY_TABLE
    found = pl.read_parquet(data / analysis.OUT / "unit_classes.parquet")
    kinds = (
        pl.read_parquet(policy / "builder_types.parquet")
        .select("builder_unit", "builder_kind")
        .unique("builder_unit")
    )
    override = {
        name: classes.FACTORY
        if kind == "factory"
        else classes.COMMANDER
        if kind == "commander"
        else classes.BUILDER
        for name, kind in kinds.iter_rows()
    }
    unit_class, class_of = {}, {}
    for row in found.iter_rows(named=True):
        kind = override.get(row["unit_def"], row["class"])
        unit_class[row["unit_def"]] = (kind, row["metal"] or 0.0, row["moves"], row["extractor"])
        class_of[row["unit_def"]] = kind
    return unit_class, class_of


class TableGame:
    """One game of the bot as the army table would have it, from its state and replay."""

    def __init__(self, state: Path, replay: Path, map_name: str | None, data: Path | None = None):
        from reason8.replays.parse import default_parser, parse_replay
        from reason8.replays.replay import Replay
        from reason8.replays.tables import replay_tables

        data = data or data_dir()
        policy = data / "datasets" / analysis.POLICY_TABLE
        types = pl.read_parquet(policy / "unit_types.parquet").sort("type")
        vocabulary = types["unit_def"].to_list()
        extractors = types.filter("extractor")["unit_def"].to_list()
        spots = (
            pl.read_parquet(policy / "metal_spots.parquet")
            .filter(pl.col("map") == map_name)
            .select("spot", "x", "z", "metal")
        )
        unit_class, class_of = _unit_classes(data)
        if str(state).endswith(".parquet") or tables.converted(state):
            game = tables.read_game(state)
        else:
            from reason8.headless.state import read_lines

            game = tables.to_tables(read_lines(state), tables.replay_name(state))
        rows = game["game"]
        name = rows["replay"][0]
        moving = (
            rows.select("replay", "unit_defs")
            .explode("unit_defs")
            .unnest("unit_defs")
            .select("replay", pl.col("name").alias("unit_def"), (~pl.col("static")).alias("moves"))
        )
        timelines = entities.timelines(
            game["events"],
            game["units"],
            game["features"],
            game["reclaim"],
            game["visibility"],
            game["work"],
            moving,
            pl.DataFrame({"replay": [name], "match_id": [0]}),
        )
        teams = {
            int(row["team"]): int(row["ally_team"])
            for row in rows["teams"][0]
            if not row.get("gaia")
        }
        self.game = analysis.Game(timelines, teams, unit_class, vocabulary, extractors, spots)
        self.hurt = analysis.hurt_events(
            self.game, game["hits"], game["events"], game["damage"], SPAN
        )
        self.visibility = game["visibility"]
        document, _ = parse_replay(default_parser(), replay)
        found = replay_tables(Replay(document), name)
        commands = builders.command_units(
            found["commands"].lazy().select(builders.COMMAND_COLUMNS),
            found["selections"].lazy(),
        ).collect()
        gestures = context_army.resolve_targets(
            self.game, context_army.gesture_table(self.game, commands, SPAN), class_of
        )
        steps = context_army.with_groups(
            context_army.with_batches(context_army.army_steps(gestures))
        )
        type_class = np.array(
            [CLASS_INDEX[class_of.get(unit, classes.OTHER)] for unit in vocabulary], np.int16
        )
        self.army = ArmyGame(
            self.game.entities,
            steps,
            self.hurt.with_columns(pl.col("team").cast(pl.Int32)),
            type_class,
        )
        self._threats: dict[int, pl.DataFrame] = {}

    def threats(self, team: int) -> pl.DataFrame:
        """The team's threats: kind, first frame, and every event's frame and place."""
        if team not in self._threats:
            events = analysis.threat_events(self.game, self.hurt, self.visibility, [team], SPAN)
            self._threats[team] = (
                events.group_by("kind", "run", maintain_order=True)
                .agg(
                    pl.col("frame").first().alias("first"),
                    pl.col("frame").alias("frames"),
                    pl.col("x").alias("xs"),
                    pl.col("z").alias("zs"),
                )
                .sort("first")
            )
        return self._threats[team]


def _open_threat(threats: pl.DataFrame, kind: str, frame: int) -> dict | None:
    """The table's threat of `kind` open at `frame`, by the events known then."""
    for row in threats.filter(pl.col("kind") == kind).iter_rows(named=True):
        frames = np.asarray(row["frames"])
        known = int(np.searchsorted(frames, frame, side="right"))
        if known == 0:
            continue
        end = min(
            frames[known - 1] + context_army.OPEN_AFTER, row["first"] + context_army.OPEN_LONGEST
        )
        if frame <= end:
            return {**row, "known": known}
    return None


def expected_features(
    found: TableGame, team: int, threat: Mapping[str, Any], frame: int, x: float, z: float
) -> np.ndarray:
    """The threat's features at `frame` (`army_loader.threat_features`) of the table's
    `threat`, its size around (x, z), as the samples store them."""
    known = threat["known"]
    values = np.zeros(len(THREAT_FEATURES), np.float32)
    values[0] = 1
    values[1 + THREAT_KINDS.index(threat["kind"])] = 1
    index = 1 + len(THREAT_KINDS)
    size = context_army.threat_size(found.game, team, frame, x, z)
    values[index:] = [
        (frame - threat["first"]) / context_army.SECOND,
        known,
        (frame - threat["frames"][known - 1]) / context_army.SECOND,
        size["enemy_metal"],
        size["enemy_units"],
        size["enemy_radar"],
        size["own_army_units"],
        size["own_army_metal"],
    ]
    return signed_log(values).astype(np.float16).astype(np.float32)


def expected_entities(view, centre: tuple[float, float]) -> dict[str, dict[int, dict[str, int]]]:
    """The entities of `view` nearest `centre` as the samples encode them, by id."""
    fields = samples.entity_fields(view, centre)
    found: dict[str, dict[int, dict[str, int]]] = {}
    for group in FIELDS:
        source = getattr(view, group)
        kept = _nearest(source["x"], source["z"], centre, samples.LIMITS[group])
        ids = source["unit_id"][kept]
        found[group] = {}
        for slot, unit in enumerate(ids.tolist()):
            found[group].setdefault(
                int(unit), {name: int(fields[group][name][slot]) for name in FIELDS[group]}
            )
    return found


def _same(group: str, name: str, logged: int, expected: int) -> bool:
    tolerance = 0
    if name in ("dx", "dz", "order_dx", "order_dz"):
        tolerance = PLACE_TOLERANCE
    elif name in ("age", "order_age"):
        tolerance = AGE_TOLERANCE
    return abs(logged - expected) <= tolerance


def _share(part: int, whole: int) -> float | None:
    return round(part / whole, 3) if whole else None


def compare_threats(lines: Iterable[str], threats: pl.DataFrame) -> dict[str, Any]:
    """The library's threats against the table's, by kind (module docs)."""
    live: dict[str, list[int]] = {kind: [] for kind in THREAT_KINDS}
    for line in lines:
        if match := BEGINS.match(line):
            live.setdefault(match.group(3), []).append(int(match.group(4)))
    table = {
        kind: threats.filter(pl.col("kind") == kind)["first"].to_list() for kind in THREAT_KINDS
    }
    found = {}
    for kind in THREAT_KINDS:
        ours, theirs = np.asarray(live[kind]), np.asarray(table[kind])

        def matched(first: np.ndarray, second: np.ndarray) -> int:
            if not first.size or not second.size:
                return 0
            return int((np.abs(first[:, None] - second[None, :]).min(1) <= THREAT_FRAMES).sum())

        found[kind] = {
            "library": int(ours.size),
            "table": int(theirs.size),
            "library_in_table": matched(ours, theirs),
            "table_in_library": matched(theirs, ours),
        }
    return found


def compare_team(lines: Sequence[str], found: TableGame, team: int) -> dict[str, Any]:
    """A team's threats and decisions' inputs against the table's (module docs)."""
    threats = found.threats(team)
    result: dict[str, Any] = {"threats": compare_threats(lines, threats)}
    by_kind: dict[str, dict[str, Any]] = {}
    groups = {
        group: {"logged": 0, "expected": 0, "in_both": 0, "equal": dict.fromkeys(fields, 0)}
        for group, fields in FIELDS.items()
    }
    for line in lines:
        match = INPUTS.match(line)
        if match is None:
            continue
        logged = parse_inputs(match)
        frame, kind = logged["frame"], logged["kind"]
        counts = by_kind.setdefault(
            kind,
            {
                "decisions": 0,
                "table_open": 0,
                "place_within_100": 0,
                "features_equal": dict.fromkeys(THREAT_FEATURES, 0),
                "features_equal_library_place": dict.fromkeys(THREAT_FEATURES, 0),
            },
        )
        counts["decisions"] += 1
        threat = _open_threat(threats, kind, frame)
        if threat is not None:
            counts["table_open"] += 1
            known = threat["known"]
            x, z = threat["xs"][known - 1], threat["zs"][known - 1]
            if np.hypot(x - logged["centre"][0], z - logged["centre"][1]) <= 100:
                counts["place_within_100"] += 1
            for name, places in (
                ("features_equal", (x, z)),
                ("features_equal_library_place", logged["centre"]),
            ):
                expected = expected_features(found, team, threat, frame, *places)
                for index, feature in enumerate(THREAT_FEATURES):
                    value = logged["features"][index]
                    if abs(value - expected[index]) <= FEATURE_TOLERANCE * max(1.0, abs(value)):
                        counts[name][feature] += 1
        view = found.army.at(frame - 1, team)
        expected = expected_entities(view, logged["centre"])
        for group in FIELDS:
            mine, theirs = logged[group], expected[group]
            totals = groups[group]
            totals["logged"] += len(mine)
            totals["expected"] += len(theirs)
            for unit, fields in mine.items():
                other = theirs.get(unit)
                if other is None:
                    continue
                totals["in_both"] += 1
                for name in FIELDS[group]:
                    totals["equal"][name] += _same(group, name, fields[name], other[name])
    result["decisions_by_kind"] = {
        kind: {
            "decisions": counts["decisions"],
            "table_open_share": _share(counts["table_open"], counts["decisions"]),
            "place_within_100_share": _share(counts["place_within_100"], counts["table_open"]),
            "features_equal_share": {
                name: _share(value, counts["table_open"])
                for name, value in counts["features_equal"].items()
            },
            "features_equal_share_library_place": {
                name: _share(value, counts["table_open"])
                for name, value in counts["features_equal_library_place"].items()
            },
        }
        for kind, counts in sorted(by_kind.items())
    }
    result["entities"] = {
        group: {
            "logged": totals["logged"],
            "expected": totals["expected"],
            "in_both_share": _share(totals["in_both"], totals["logged"]),
            "expected_logged_share": _share(totals["in_both"], totals["expected"]),
            "fields_equal_share": {
                name: _share(value, totals["in_both"]) for name, value in totals["equal"].items()
            },
        }
        for group, totals in groups.items()
    }
    return result


def compare_game(
    lines_by_team: Mapping[int, Sequence[str]],
    state: Path,
    replay: Path,
    map_name: str | None = None,
) -> dict[int, dict[str, Any]]:
    """`compare_team` for every team whose army logged inputs."""
    if map_name is None:
        from reason8.replays.parse import default_parser, parse_replay
        from reason8.replays.replay import Replay

        document, _ = parse_replay(default_parser(), replay)
        map_name = Replay(document).meta.get("map")
    found = TableGame(state, replay, map_name)
    return {
        team: compare_team(lines, found, team)
        for team, lines in sorted(lines_by_team.items())
        if any(INPUTS.match(line) for line in lines)
    }
