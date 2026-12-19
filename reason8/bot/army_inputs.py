"""The army model's threats and inputs as the library had them in a game, checked against
the army table built from the state export and the replay of the same game.

The library logs every threat it sees and the inputs of the first gesture of every moment
of the army model (``ai/native/ArmyAnswers.cpp``)::

    frame 3600: threat 4 front begins at frame 3590 at 2350 4120; reaction 4.7 s
    frame 3600: moment: inputs at 2350 4120; moment 0 0.69 0.69; threats
        0:0:8:0.69:2.3:... 400:-120:1:...; base -1200 300; vector 1 4.5 0 1 3 2;
        army 101:52:-40:12:100:0:30:-8:2:0 ...; enemies ...; hurt ...; remembered ...;
        allies ...

(a threat is ``dx:dz:kinds`` and its numbers, an army unit is
``id:type:dx:dz:health:order:order_dx:order_dz:order_age:group``, an enemy
``id:type:dx:dz:health:flags``, a hurt unit ``id:class:dx:dz:age:flags``, a remembered
enemy ``id:type:dx:dz:age:flags``, an ally ``id:type:dx:dz:health``.)

`compare_game` builds what the army table would hold for the game from its state export
and replay, with the code that builds the table (`reason8.analysis.army.hurt_events`,
`threat_events`, `reason8.context.army` for the steps and the threat's size,
`reason8.context.army_loader.ArmyGame` for the entities, `reason8.army.samples
.entity_fields` for their encoding), and counts where the library's differ:

- threats, by kind: the library's and the table's, and how many of each have one of the
  same kind on the other side beginning within `THREAT_FRAMES` of it;
- for each moment, the table's threats open at its frame, joined as the table joins them
  (`reason8.context.army.merge_places`): whether there are as many, and of those in the
  same order whether their places lie within 100 map units and their kinds agree;
- for each group of entities, nearest to the library's threats, those in both (by unit
  id) and each field of them. Radar blips are off by radar's error on both sides (the
  table draws its own, `army_loader.radar_error`), so their places are counted apart.

The table is built with the entities of the state format the team's army model was trained
on, which its ``model`` record names (`reason8.bot.events.state_format`): with the
positions each second, structures' health and sight coverage of format 8, or without.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from reason8.analysis import army as analysis
from reason8.analysis import unit_classes as classes
from reason8.army import samples
from reason8.bot import engine_log, events
from reason8.bot.events import Event
from reason8.context import army as context_army
from reason8.context import builders, entities
from reason8.context.army_loader import CLASS_INDEX, THREAT_KINDS, ArmyGame
from reason8.headless import tables
from reason8.paths import data_dir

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


def group_of(rows: Iterable[Sequence[int]], group: str) -> dict[int, dict[str, int]]:
    """The entities of one group of a moment's inputs, by id (the first of an id kept)."""
    found: dict[int, dict[str, int]] = {}
    for row in rows:
        values = [int(value) for value in row]
        found.setdefault(values[0], dict(zip(FIELDS[group], values[1:], strict=True)))
    return found


def inputs_of(event: Event) -> dict[str, Any]:
    """An ``army_inputs`` record as the comparison takes it."""
    return {
        "frame": event.frame,
        "centre": (float(event.centre[0]), float(event.centre[1])),
        "moment": [float(value) for value in event.moment],
        "threats": [
            {
                "dx": int(row[0]),
                "dz": int(row[1]),
                "kinds": int(row[2]),
                "numbers": [float(value) for value in row[3:]],
            }
            for row in event.threats
        ],
        "base": (int(event.base[0]), int(event.base[1])),
        "has_vector": bool(event.has_vector),
        **{group: group_of(getattr(event, group) or [], group) for group in FIELDS},
    }


def _records(items: Iterable[Event | str]) -> list[Event]:
    return engine_log.records(items, engine_log.army)


def _unit_classes(data: Path, policy: Path) -> tuple[dict, dict]:
    """The unit classes of the army table (`reason8.analysis.army.load_settings`), with the
    builders of the policy table `policy`."""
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
    """One game of the bot as the army table would have it, from its state and replay: with
    `format_8` as from state format 8, else as format 7 placed units. The unit types and
    metal spots are those of the policy table `policy` (by default the current one,
    `reason8.context.army.POLICY_TABLE`, which the models the bot plays are trained on)."""

    def __init__(
        self,
        state: Path,
        replay: Path,
        map_name: str | None,
        data: Path | None = None,
        policy: Path | None = None,
        format_8: bool = False,
    ):
        from reason8.replays.parse import default_parser, parse_replay
        from reason8.replays.replay import Replay
        from reason8.replays.tables import replay_tables

        data = data or data_dir()
        policy = policy or data / "datasets" / context_army.POLICY_TABLE
        types = pl.read_parquet(policy / "unit_types.parquet").sort("type")
        vocabulary = types["unit_def"].to_list()
        extractors = types.filter("extractor")["unit_def"].to_list()
        spots = (
            pl.read_parquet(policy / "metal_spots.parquet")
            .filter(pl.col("map") == map_name)
            .select("spot", "x", "z", "metal")
        )
        unit_class, class_of = _unit_classes(data, policy)
        if str(state).endswith(".parquet") or tables.converted(state):
            game = tables.read_game(state)
        else:
            from reason8.headless.state import read_lines

            game = tables.to_tables(read_lines(state, snapshots=True), tables.replay_name(state))
        rows = game["game"]
        name = rows["replay"][0]
        timelines = entities.game_timelines(game, format_8=format_8)
        teams = {
            int(row["team"]): int(row["ally_team"])
            for row in rows["teams"][0]
            if not row.get("gaia")
        }
        self.game = analysis.Game(
            timelines, teams, unit_class, vocabulary, extractors, spots, state=game
        )
        # the whole game the state holds
        self.span = int(rows["last_frame"][0])
        self.hurt = analysis.hurt_events(
            self.game, game["hits"], game["events"], game["damage"], self.span
        )
        self.visibility = game["visibility"]
        document, _ = parse_replay(default_parser(), replay)
        found = replay_tables(Replay(document), name)
        commands = builders.command_units(
            found["commands"].lazy().select(builders.COMMAND_COLUMNS),
            found["selections"].lazy(),
        ).collect()
        gestures = context_army.resolve_targets(
            self.game, context_army.gesture_table(self.game, commands, self.span), class_of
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
            events = analysis.threat_events(
                self.game,
                self.hurt,
                self.visibility,
                [team],
                self.span,
                sighted_senses=context_army.SIGHTED_SENSES,
            )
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


def table_moment_threats(threats: pl.DataFrame, frame: int) -> list[dict[str, Any]]:
    """The table's threats open at `frame`, joined (`reason8.context.army.moment_rows`): for
    each, its place, the bits of its kinds and its latest event's frame; most recent
    first."""
    present = []
    for row in threats.iter_rows(named=True):
        frames = np.asarray(row["frames"])
        spans = context_army.open_spans(frames)
        if not any(start <= frame <= end for start, end in spans):
            continue
        known = int(np.searchsorted(frames, frame, side="right"))
        present.append((row, known))
    xs = np.array([row["xs"][known - 1] for row, known in present], np.float64)
    zs = np.array([row["zs"][known - 1] for row, known in present], np.float64)
    groups = context_army.merge_places(xs, zs)
    joined = []
    for group in range(int(groups.max()) + 1 if groups.size else 0):
        members = [present[k] for k in np.nonzero(groups == group)[0]]
        row, known = max(members, key=lambda item: item[0]["frames"][item[1] - 1])
        joined.append(
            {
                "x": float(row["xs"][known - 1]),
                "z": float(row["zs"][known - 1]),
                "kinds": sum(1 << THREAT_KINDS.index(r["kind"]) for r, _ in members),
                "latest": max(r["frames"][k - 1] for r, k in members),
            }
        )
    joined.sort(key=lambda item: -item["latest"])
    return joined[: samples.MAX_THREATS]


def expected_entities(
    view, centre: tuple[float, float], near: np.ndarray
) -> dict[str, dict[int, dict[str, int]]]:
    """The entities of `view` nearest any of the places `near`, placed relative to
    `centre`, as the samples encode them, by id."""
    fields = samples.entity_fields(view, centre, near)
    found: dict[str, dict[int, dict[str, int]]] = {}
    for group in FIELDS:
        source = getattr(view, group)
        kept = samples._nearest_any(
            np.asarray(source["x"], np.float64),
            np.asarray(source["z"], np.float64),
            near,
            samples.LIMITS[group],
        )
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


def compare_threats(lines: Iterable[Event | str], threats: pl.DataFrame) -> dict[str, Any]:
    """The library's threats (its records, or its army lines) against the table's, by kind
    (module docs)."""
    live: dict[str, list[int]] = {kind: [] for kind in THREAT_KINDS}
    for event in _records(lines):
        if event.kind == "threat_begins":
            live.setdefault(event.threat_kind, []).append(event.first_frame)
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


def compare_team(lines: Sequence[Event | str], found: TableGame, team: int) -> dict[str, Any]:
    """A team's threats and moments' inputs against the table's (module docs)."""
    lines = _records(lines)
    threats = found.threats(team)
    result: dict[str, Any] = {"threats": compare_threats(lines, threats)}
    moments = {"moments": 0, "same_count": 0, "compared": 0, "place_within_100": 0, "kinds": 0}
    groups = {
        group: {"logged": 0, "expected": 0, "in_both": 0, "equal": dict.fromkeys(fields, 0)}
        for group, fields in FIELDS.items()
    }
    radar_places = {"compared": 0, "within_150": 0}
    for event in lines:
        if event.kind != "army_inputs":
            continue
        logged = inputs_of(event)
        frame = logged["frame"]
        centre = logged["centre"]
        table = table_moment_threats(threats, frame)
        moments["moments"] += 1
        moments["same_count"] += len(table) == len(logged["threats"])
        for mine, theirs in zip(logged["threats"], table, strict=False):
            moments["compared"] += 1
            x, z = centre[0] + mine["dx"], centre[1] + mine["dz"]
            moments["place_within_100"] += bool(np.hypot(x - theirs["x"], z - theirs["z"]) <= 100)
            moments["kinds"] += mine["kinds"] == theirs["kinds"]
        near = np.array(
            [(centre[0] + item["dx"], centre[1] + item["dz"]) for item in logged["threats"]]
            or [centre],
            np.float64,
        )
        view = found.army.at(frame - 1, team)
        expected = expected_entities(view, centre, near)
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
                radar = group == "enemies" and not fields["flags"] & samples.IN_SIGHT
                for name in FIELDS[group]:
                    if radar and name in ("dx", "dz"):
                        continue
                    totals["equal"][name] += _same(group, name, fields[name], other[name])
                if radar:
                    radar_places["compared"] += 1
                    radar_places["within_150"] += bool(
                        np.hypot(fields["dx"] - other["dx"], fields["dz"] - other["dz"]) <= 150
                    )
    result["moments"] = {
        "moments": moments["moments"],
        "same_count_share": _share(moments["same_count"], moments["moments"]),
        "place_within_100_share": _share(moments["place_within_100"], moments["compared"]),
        "kinds_equal_share": _share(moments["kinds"], moments["compared"]),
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
    # the places of radar blips in sight on neither side: both off by radar's error
    result["entities"]["enemies"]["radar_places_within_150_share"] = _share(
        radar_places["within_150"], radar_places["compared"]
    )
    return result


def compare_game(
    lines_by_team: Mapping[int, Sequence[Event | str]],
    state: Path,
    replay: Path,
    map_name: str | None = None,
    policy_dir: Path | None = None,
) -> dict[int, dict[str, Any]]:
    """`compare_team` for every team whose army logged inputs, against the table of the
    state format its army model reads (``state_format`` in the result), with the unit types
    of the policy table `policy_dir` (`TableGame`)."""
    if map_name is None:
        from reason8.replays.parse import default_parser, parse_replay
        from reason8.replays.replay import Replay

        document, _ = parse_replay(default_parser(), replay)
        map_name = Replay(document).meta.get("map")
    by_team = {team: _records(lines) for team, lines in sorted(lines_by_team.items())}
    by_team = {
        team: records
        for team, records in by_team.items()
        if any(event.kind == "army_inputs" for event in records)
    }
    formats = {team: events.state_format(lines_by_team[team], "army") for team in by_team}
    games = {
        state_format: TableGame(
            state,
            replay,
            map_name,
            policy=policy_dir,
            format_8=state_format >= tables.ARMY_FORMAT,
        )
        for state_format in sorted(set(formats.values()))
    }
    return {
        team: {
            "state_format": formats[team],
            **compare_team(records, games[formats[team]], team),
        }
        for team, records in by_team.items()
    }
