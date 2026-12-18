"""The army's missions of one game, read from the bot's event files.

A mission is the job the player gives the army: one main target, kept from the
decision that chose it to the decision that leaves it. Two readers give the same rows
(`Missions`), kept apart because they measure different things:

`logged_missions`
    the missions of the data-collection games, as the rebuilt general logs them: a team
    logs the option ``general_missions`` in use as ``missions`` on ``general_models``
    (``draw`` or ``off``), and every ``general_decision`` its ``moment``,
    ``main_target``, ``target_change`` and ``reorder_p``. With ``draw`` it also logs the
    open ``mission`` and ``target_held``, and a decision that draws a target among the
    model's candidates the draw (``candidates``, ``first_choice``, ``drawn``,
    ``draw_p``) with the new mission's id. One ``general_mission`` event per
    mission says when and why the hold ended (``reason``, ``contact_frame``,
    ``released_frame``). A mission runs from the draw to the first decision after the
    release where the model changes target (``target_change``), which logs no mission,
    as the plan defines it. ``target_held`` is checked against the release, not read.
`approximate_missions`
    the games of the present general, which has no main target: a decision's target is
    the cell it sends most units to, and a mission lasts while that cell stays within a
    cell of the mission's first one. This is how the plan measured missions before the
    rebuild; it cannot tell a target the player held from one it merely kept choosing.

Each reader refuses the other's games, and every mission has a ``status`` (`STATUSES`):
only those of `SCORED` are complete examples. A draw within `TAIL_SECONDS` of the end of
the team's previous mission is not scored (``inside_tail``): the plan waits at least that
long before the next draw, so that two missions never share a fight. A line that breaks
the contract raises, naming its team and frame, so that a malformed game is never scored.

In both, the units sent are those ordered, during the mission, to a cell within a cell of
the target: the player's orders name a cell of the library's grid, not a place.
"""

from __future__ import annotations

import itertools
import json
import math
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import polars as pl

from reason8.analysis import threat_outcomes
from reason8.bot import events
from reason8.replays.replay import GAME_SPEED

#: The library's grid (`GeneralInputs.h`): map units per cell, and cells per side. Cells are
#: numbered row by row, flipped so that the player's start lies in the low corner.
CELL = 1024
SIDE = 12
#: Two cells this many cells apart or fewer, on either axis, are the same target.
SAME_TARGET_CELLS = 1
DECISION = "general_decision"
MISSION_END = "general_mission"
#: Logged once per team at the start of a game; its ``missions`` is the value of the
#: option ``general_missions`` in use.
MODELS = "general_models"
#: The general's own lines, which none may follow at a ``game_end`` release.
GENERAL_KINDS = (DECISION, "general_inputs", MISSION_END)
#: The option's values: ``draw`` draws and holds, ``off`` plays as a lobby game.
DRAW = "draw"
MISSION_OPTIONS = ("off", DRAW)
#: The fields of a decision that draws, logged together or not at all.
DRAW_FIELDS = ("candidates", "first_choice", "drawn", "draw_p")
#: The fields every decision of a team with ``draw`` logs, and no decision with ``off``.
HOLD_FIELDS = ("mission", "target_held")
#: Fights under way when a mission ends count this long after it, the rule by which threats
#: close; the plan's next draw of the team waits as long.
TAIL_SECONDS = threat_outcomes.AFTER_SECONDS
#: The plan's hold: until this long after the first contact at the target, or until this
#: long after the draw without contact.
HOLD_AFTER_CONTACT_SECONDS = 30
HOLD_LIMIT_SECONDS = 150
#: The candidates' centres lie at least this far apart, in map units.
CANDIDATE_SPACING = 1500.0
#: Why a hold ended, as ``general_mission`` logs it.
REASONS = ("contact", "limit", "game_end")

#: How a mission ended, a closed set:
#: ``approximate``, a mission of the present general (`approximate_missions`);
#: ``complete``, released by the protocol and ended at the model's next target change;
#: ``game_end``, the game ended before the model changed target after the release;
#: ``inside_tail``, drawn within `TAIL_SECONDS` of the end of the team's previous mission,
#: which the library does not do: kept as a check.
STATUSES = ("approximate", "complete", "game_end", "inside_tail")
#: The missions that are complete examples, scored.
SCORED = ("approximate", "complete")
#: The plan draws the target among the model's three most likely, each with the same chance.
DRAWN_AMONG = 3
CANDIDATE = pl.Struct({"cell": pl.Int32, "x": pl.Float64, "z": pl.Float64, "p": pl.Float64})

MISSION_SCHEMA = {
    "team": pl.Int32,
    "mission": pl.Int64,
    "start_frame": pl.Int64,
    "end_frame": pl.Int64,
    "target_cell": pl.Int32,
    "target_x": pl.Float64,
    "target_z": pl.Float64,
    "source": pl.String,  # logged or approximate
    "status": pl.String,  # one of STATUSES
    # logged missions only: the draw and how the hold ended
    "drawn": pl.Int32,
    "first_choice": pl.Int32,
    "draw_p": pl.Float64,
    "released_frame": pl.Int64,
    "reason": pl.String,
    "logged_contact_frame": pl.Int64,
    "candidates": pl.List(CANDIDATE),  # every target drawn among, with the model's chance
}
UNIT_SCHEMA = {"team": pl.Int32, "mission": pl.Int64, "unit_id": pl.Int64, "sent_frame": pl.Int64}


@dataclass(frozen=True, kw_only=True)
class Missions:
    """A game's missions (`MISSION_SCHEMA`) and the units sent in each (`UNIT_SCHEMA`), with
    how they were found: ``logged`` or ``approximate``."""

    missions: pl.DataFrame
    units: pl.DataFrame
    source: str


def read_lines(paths: Iterable[Path], kinds: Sequence[str]) -> list[dict[str, Any]]:
    """The lines of the event files `paths` of `kinds`, as written, in the files' order.
    The record classes of `reason8.bot.events` keep only the fields they know, and the
    rebuilt general adds fields to ``general_decision``: these lines keep all of them."""
    markers = [f'"kind":"{kind}"' for kind in kinds]
    found = []
    for path in paths:
        with path.open(encoding="utf-8") as lines:
            for text in lines:
                if any(marker in text for marker in markers):
                    found.append(json.loads(text))
    return found


def game_lines(game_dir: Path) -> list[dict[str, Any]]:
    """The lines of an evaluation game's event files that the readers need."""
    paths = events.event_files(game_dir / "run")
    return read_lines(paths, (MODELS, DECISION, MISSION_END))


def logged_missions(lines: Sequence[dict[str, Any]], last_frame: int) -> Missions:
    """The drawn missions of a data-collection game (module docs), of the teams that log
    ``missions`` ``draw`` on ``general_models``. Raises `ValueError` for a game of the
    present general, whose decisions log no ``target_change``, and for a line that breaks
    the logging contract, naming its team and frame: such a game is not scored."""
    decisions = [line for line in lines if line["kind"] == DECISION and line["team"] >= 0]
    unlogged = sum("target_change" not in line for line in decisions)
    if unlogged:
        raise ValueError(
            f"{unlogged} of {len(decisions)} decisions log no target_change: not a game of "
            "the rebuilt general (approximate_missions reads those)"
        )
    options = _mission_options(lines, {line["team"] for line in decisions})
    releases = _releases(lines)
    missions, units = [], []
    for team, team_decisions in _decisions_by_team(lines):
        for decision in team_decisions:
            _check_decision(team, decision, options[team])
        if options[team] != DRAW:
            continue
        found, sent = _team_missions(team, team_decisions, releases, last_frame)
        missions += found
        units += sent
    drawn = {(row["team"], row["mission"]) for row in missions}
    for team, mission in sorted(set(releases) - drawn):
        raise ValueError(f"team {team}: general_mission of mission {mission} has no draw")
    _check_game_ends(lines, missions, releases)
    return Missions(
        missions=_frame(missions, MISSION_SCHEMA), units=_frame(units, UNIT_SCHEMA), source="logged"
    )


def approximate_missions(
    lines: Sequence[dict[str, Any]],
    map_x: float,
    map_z: float,
    starts: Mapping[int, tuple[float, float]],
    last_frame: int,
) -> Missions:
    """The missions of a game of the present general (module docs). `map_x` and `map_z` are
    the map's size, which with each team's start (`starts`: x, z) places the cells. The
    starts come from the game, not the event file: a team whose builders BARb commands
    logs none. Raises `ValueError` for a game of the rebuilt general, which logs draws or
    missions: `logged_missions` reads those."""
    logged = sum(
        "mission" in line or "drawn" in line or "target_change" in line
        for line in lines
        if line["kind"] == DECISION
    )
    if logged or any(line["kind"] == MISSION_END for line in lines):
        raise ValueError(
            f"{logged} decisions log the rebuilt general's fields: read the game with "
            "logged_missions"
        )
    missions, units = [], []
    for team, decisions in _decisions_by_team(lines):
        layout = Layout.of(map_x, map_z, *starts[team])
        current: dict[str, Any] | None = None
        for decision in decisions:
            cell = most_sent_cell(decision.get("orders") or [])
            if cell is None:
                continue
            if current is None or not same_target(cell, current["target_cell"]):
                if current is not None:
                    missions.append(_closed(current, decision["frame"], "approximate"))
                x, z = layout.centre(cell)
                current = _opened(team, len(missions), decision["frame"], cell, x, z, "approximate")
            units.extend(_sent(current, decision))
        if current is not None:
            missions.append(_closed(current, last_frame, "approximate"))
    return Missions(
        missions=_frame(missions, MISSION_SCHEMA),
        units=_frame(units, UNIT_SCHEMA),
        source="approximate",
    )


@dataclass(frozen=True, kw_only=True)
class Layout:
    """The library's cells of a map for one player (`GeneralInputs.h`, ``Layout``)."""

    columns: int
    rows: int
    flip_x: bool
    flip_z: bool

    @classmethod
    def of(cls, map_x: float, map_z: float, start_x: float, start_z: float) -> Layout:
        return cls(
            columns=min(max(int(map_x) // CELL, 1), SIDE),
            rows=min(max(int(map_z) // CELL, 1), SIDE),
            flip_x=start_x > map_x / 2,
            flip_z=start_z > map_z / 2,
        )

    def centre(self, cell: int) -> tuple[float, float]:
        """The map's place at the middle of a grid cell."""
        grid_x, grid_z = cell % SIDE, cell // SIDE
        column = self.columns - 1 - grid_x if self.flip_x else grid_x
        row = self.rows - 1 - grid_z if self.flip_z else grid_z
        return (column + 0.5) * CELL, (row + 0.5) * CELL


def same_target(cell: int, other: int) -> bool:
    """Whether two grid cells are within `SAME_TARGET_CELLS` of each other on both axes;
    the flip of a player's grid keeps distances."""
    return (
        abs(cell % SIDE - other % SIDE) <= SAME_TARGET_CELLS
        and abs(cell // SIDE - other // SIDE) <= SAME_TARGET_CELLS
    )


def most_sent_cell(orders: Sequence[Sequence[int]]) -> int | None:
    """The cell of `orders` (unit, cell) the most units are sent to; of cells sent equally
    many, the lowest; None without orders."""
    counts = Counter(cell for _, cell in orders)
    if not counts:
        return None
    return min(counts, key=lambda cell: (-counts[cell], cell))


def _decisions_by_team(lines: Sequence[dict[str, Any]]) -> Iterator[tuple[int, list[dict]]]:
    by_team: dict[int, list[dict]] = {}
    for line in lines:
        if line["kind"] == DECISION and line["team"] >= 0:
            by_team.setdefault(line["team"], []).append(line)
    for team in sorted(by_team):
        yield team, sorted(by_team[team], key=lambda line: line["frame"])


def _opened(
    team: int, mission: int, frame: int, cell: int, x: float, z: float, source: str
) -> dict:
    return {
        "team": team,
        "mission": mission,
        "start_frame": frame,
        "target_cell": cell,
        "target_x": float(x),
        "target_z": float(z),
        "source": source,
        "status": None,
        "candidates": None,
        "drawn": None,
        "first_choice": None,
        "draw_p": None,
        "released_frame": None,
        "reason": None,
        "logged_contact_frame": None,
    }


def _check_game_ends(
    lines: Sequence[dict[str, Any]],
    missions: Sequence[dict[str, Any]],
    releases: Mapping[tuple[int, int], dict[str, Any]],
) -> None:
    """Raise `ValueError` when the general of a team goes on after its ``game_end`` release:
    a line of `GENERAL_KINDS` comes later. The library releases its other parts after the
    general, so their summaries (and any kind added later) may follow."""
    last: dict[int, dict[str, Any]] = {}
    for line in lines:
        if line["kind"] not in GENERAL_KINDS:
            continue
        if line["team"] not in last or line["frame"] > last[line["team"]]["frame"]:
            last[line["team"]] = line
    for mission in missions:
        if mission["reason"] != "game_end":
            continue
        written = releases[mission["team"], mission["mission"]]["frame"]
        later = last.get(mission["team"])
        if later is not None and later["frame"] > written:
            raise ValueError(
                f"team {mission['team']}, mission {mission['mission']}: released for game_end "
                f"at frame {written}, but logs {later['kind']} at frame {later['frame']}"
            )


def _mission_options(lines: Sequence[dict[str, Any]], teams: set[int]) -> dict[int, str]:
    """The value of ``general_missions`` each team of `teams` logs on ``general_models``."""
    logged: dict[int, list[Any]] = {}
    for line in lines:
        if line["kind"] == MODELS:
            logged.setdefault(line["team"], []).append(line.get("missions"))
    options = {}
    for team in sorted(teams):
        values = logged.get(team, [])
        if len(values) != 1:
            raise ValueError(f"team {team}: {len(values)} general_models lines, not one")
        if values[0] not in MISSION_OPTIONS:
            raise ValueError(f"team {team}: general_models logs missions {values[0]!r}")
        options[team] = values[0]
    return options


def _releases(lines: Sequence[dict[str, Any]]) -> dict[tuple[int, int], dict[str, Any]]:
    """Each ``general_mission`` by team and mission; raises for a second one of a mission
    and for fields of the wrong kind."""
    releases: dict[tuple[int, int], dict[str, Any]] = {}
    for line in lines:
        if line["kind"] != MISSION_END:
            continue
        where = f"team {line['team']}, general_mission at frame {line['frame']}"
        mission = line.get("mission")
        if not _is_int(mission):
            raise ValueError(f"{where}: mission {mission!r} is no mission id")
        if line.get("reason") not in REASONS:
            raise ValueError(f"{where}: reason {line.get('reason')!r} is not one of {REASONS}")
        contact, released = line.get("contact_frame"), line.get("released_frame")
        if (
            "contact_frame" not in line
            or not _is_int(released)
            or not (contact is None or _is_int(contact))
        ):
            raise ValueError(f"{where}: released_frame {released!r}, contact_frame {contact!r}")
        if line["frame"] < released:
            raise ValueError(f"{where}: written before its released_frame {released}")
        if (line["team"], mission) in releases:
            raise ValueError(f"{where}: a second general_mission of mission {mission}")
        releases[line["team"], mission] = line
    return releases


def _check_decision(team: int, decision: dict[str, Any], option: str) -> None:
    """Raise `ValueError` when a decision lacks what every decision of the rebuilt general
    logs, or logs the draw's fields with ``off`` or only some of them with ``draw``."""
    where = f"team {team}, decision at frame {decision['frame']}"
    target = decision.get("main_target")
    if not _is_int(decision.get("moment")):
        raise ValueError(f"{where}: moment {decision.get('moment')!r}")
    if "main_target" not in decision:
        raise ValueError(f"{where}: logs no main_target")
    if target is not None and not _is_place(target):
        raise ValueError(f"{where}: main_target {target!r} is no cell and place")
    change = decision.get("target_change")
    if not isinstance(change, bool) or (change and target is None):
        raise ValueError(f"{where}: target_change {change!r} with main_target {target!r}")
    chance = decision.get("reorder_p")
    if not _is_number(chance) or not 0 <= chance <= 1:
        raise ValueError(f"{where}: reorder_p {chance!r} is no chance")
    logged = [field for field in (*DRAW_FIELDS, *HOLD_FIELDS) if field in decision]
    if option != DRAW:
        if logged:
            raise ValueError(f"{where}: logs {', '.join(logged)} with missions {option!r}")
        return
    missing = [field for field in HOLD_FIELDS if field not in decision]
    if missing:
        raise ValueError(f"{where}: logs no {', '.join(missing)} with missions 'draw'")
    drawing = [field for field in DRAW_FIELDS if field in decision]
    if drawing and len(drawing) != len(DRAW_FIELDS):
        raise ValueError(f"{where}: logs only {', '.join(drawing)} of the draw's fields")


def _team_missions(
    team: int,
    decisions: Sequence[dict[str, Any]],
    releases: Mapping[tuple[int, int], dict[str, Any]],
    last_frame: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """The missions of one team that draws, and the units sent in them: each from its draw
    to the first decision at or after its release with a target change, which logs no
    mission. A target change with no mission open and outside the tail must draw: the
    library draws at every such decision but on grids with fewer than `DRAWN_AMONG` cells
    far enough apart, which the Screen's maps are not."""
    missions: list[dict[str, Any]] = []
    units: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    for decision in decisions:
        frame = decision["frame"]
        where = f"team {team}, decision at frame {frame}"
        in_tail = bool(missions) and frame < missions[-1]["end_frame"] + TAIL_SECONDS * GAME_SPEED
        if "drawn" in decision:
            if current is not None:
                raise ValueError(f"{where}: draws while mission {current['mission']} is open")
            current = _drawn(team, decision, releases, len(missions))
            if in_tail:
                current["status"] = "inside_tail"
            _check_hold(where, decision, current, frame)
            units.extend(_sent(current, decision))
            continue
        if current is not None and frame >= current["released_frame"]:
            if current["reason"] == "game_end" and frame > current["released_frame"]:
                raise ValueError(f"{where}: decides after the game_end release")
            if decision["target_change"]:
                _check_hold(where, decision, None, frame)
                missions.append(_closed(current, frame, "complete"))
                current = None
                continue
        if current is None and decision["target_change"] and not in_tail:
            raise ValueError(f"{where}: changes target with no mission open and does not draw")
        _check_hold(where, decision, current, frame)
        if current is not None:
            units.extend(_sent(current, decision))
    if current is not None:
        missions.append(_closed(current, last_frame, "game_end"))
    return missions, units


def _check_hold(
    where: str, decision: dict[str, Any], current: dict[str, Any] | None, frame: int
) -> None:
    """Raise `ValueError` unless a decision logs the open mission (None for none) and
    ``target_held`` while the target is held: from the draw to the last decision before the
    release, and keeps the drawn target as its main target meanwhile. The drawing decision
    holds even when the game ends in its frame."""
    mission = decision["mission"]
    expected = None if current is None else current["mission"]
    if not (mission is None or _is_int(mission)) or mission != expected:
        raise ValueError(f"{where}: mission {mission!r}, not the open {expected!r}")
    held = decision["target_held"]
    if not isinstance(held, bool):
        raise ValueError(f"{where}: target_held {held!r}")
    holding = current is not None and (frame < current["released_frame"] or "drawn" in decision)
    if held != holding:
        state = "held" if holding else "released"
        raise ValueError(f"{where}: target_held {held} while the target is {state}")
    target = decision["main_target"]
    if holding and (
        target is None
        or (target["cell"], target["x"], target["z"])
        != (current["target_cell"], current["target_x"], current["target_z"])
    ):
        raise ValueError(f"{where}: main_target {target!r} moves while the target is held")


def _drawn(
    team: int,
    decision: dict[str, Any],
    releases: Mapping[tuple[int, int], dict[str, Any]],
    next_mission: int,
) -> dict[str, Any]:
    release = releases.get((team, decision["mission"]))
    _check_draw(team, decision, release, next_mission)
    candidates = [
        {"cell": found["cell"], "x": found["x"], "z": found["z"], "p": found["p"]}
        for found in decision["candidates"]
    ]
    target = candidates[decision["drawn"]]
    found = _opened(
        team,
        decision["mission"],
        decision["frame"],
        target["cell"],
        target["x"],
        target["z"],
        "logged",
    )
    found.update(
        candidates=candidates,
        drawn=decision["drawn"],
        first_choice=decision["first_choice"],
        draw_p=decision["draw_p"],
        released_frame=release["released_frame"],
        reason=release["reason"],
        logged_contact_frame=release["contact_frame"],
    )
    return found


def _check_draw(
    team: int, decision: dict[str, Any], release: dict[str, Any] | None, next_mission: int
) -> None:
    """Raise `ValueError` naming the team and mission when a draw is not the contract's:
    the team's next mission id; `DRAWN_AMONG` candidates with chances, in the model's order
    and `CANDIDATE_SPACING` apart; the drawn one the main target; an even chance of the
    draw; and one release that follows the plan's hold."""
    frame = decision["frame"]
    where = f"team {team}, mission {decision['mission']} at frame {frame}"
    if not _is_int(decision["mission"]) or decision["mission"] != next_mission:
        raise ValueError(f"{where}: not the team's next mission id, {next_mission}")
    candidates = decision["candidates"]
    if not isinstance(candidates, list) or len(candidates) != DRAWN_AMONG:
        count = len(candidates) if isinstance(candidates, list) else None
        raise ValueError(f"{where}: drawn among {count} candidates, not {DRAWN_AMONG}")
    if not all(_is_place(found) and _is_number(found.get("p")) for found in candidates):
        raise ValueError(f"{where}: a candidate lacks its cell, place or chance")
    if not all(0 <= found["p"] <= 1 for found in candidates):
        raise ValueError(f"{where}: a candidate's chance is outside 0 to 1")
    if candidates != sorted(candidates, key=lambda found: (-found["p"], found["cell"])):
        raise ValueError(f"{where}: the candidates are not in the model's order")
    cells = [found["cell"] for found in candidates]
    if len(set(cells)) != len(cells) or not all(0 <= cell < SIDE * SIDE for cell in cells):
        raise ValueError(f"{where}: candidate cells {cells} are not distinct cells of the grid")
    for one, other in itertools.combinations(candidates, 2):
        if math.dist((one["x"], one["z"]), (other["x"], other["z"])) < CANDIDATE_SPACING:
            raise ValueError(f"{where}: candidates {one['cell']} and {other['cell']} are close")
    for field in ("drawn", "first_choice"):
        index = decision[field]
        if not _is_int(index) or not 0 <= index < DRAWN_AMONG:
            raise ValueError(f"{where}: {field} {index!r} is no candidate's index")
    if decision["first_choice"] != 0:
        raise ValueError(f"{where}: first_choice {decision['first_choice']} is not the first")
    chance = decision["draw_p"]
    if not _is_number(chance) or not math.isclose(chance, 1 / DRAWN_AMONG):
        raise ValueError(f"{where}: draw_p {chance!r} is not the even chance of the draw")
    drawn = candidates[decision["drawn"]]
    target = decision["main_target"]
    if (
        not decision["target_change"]
        or target is None
        or any(target[field] != drawn[field] for field in ("cell", "x", "z"))
    ):
        raise ValueError(f"{where}: main_target {target!r} is not the drawn candidate")
    if release is None:
        raise ValueError(f"{where}: no general_mission releases it")
    _check_release(where, frame, release)


def _check_release(where: str, frame: int, release: dict[str, Any]) -> None:
    """Raise `ValueError` unless the release follows the plan's hold of a draw at `frame`:
    contact only while held, and a release at the hold's end, or for ``game_end`` before
    it."""
    contact, released = release["contact_frame"], release["released_frame"]
    limit = frame + HOLD_LIMIT_SECONDS * GAME_SPEED
    if not frame <= (frame if contact is None else contact) <= min(released, limit):
        raise ValueError(
            f"{where}: contact_frame {contact} and released_frame {released} are not in order "
            f"after the draw, within its limit {limit}"
        )
    deadline = limit if contact is None else contact + HOLD_AFTER_CONTACT_SECONDS * GAME_SPEED
    match release["reason"]:
        case "contact":
            matches = contact is not None and released == deadline
        case "limit":
            matches = contact is None and released == deadline
        case "game_end":
            matches = released <= deadline
    if not matches:
        raise ValueError(
            f"{where}: released at {released} for {release['reason']} with contact_frame {contact}"
        )


def _closed(mission: dict[str, Any], frame: int, ending: str) -> dict[str, Any]:
    """`mission` ended at `frame`; a status found before (a draw inside the tail) stays."""
    return {**mission, "end_frame": frame, "status": mission["status"] or ending}


def _sent(mission: dict[str, Any], decision: dict[str, Any]) -> Iterator[dict[str, Any]]:
    for unit, cell in decision.get("orders") or []:
        if same_target(cell, mission["target_cell"]):
            yield {
                "team": mission["team"],
                "mission": mission["mission"],
                "unit_id": unit,
                "sent_frame": decision["frame"],
            }


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def _is_place(value: Any) -> bool:
    """A cell of the grid with its centre: ``cell``, ``x``, ``z``."""
    return (
        isinstance(value, dict)
        and _is_int(value.get("cell"))
        and _is_number(value.get("x"))
        and _is_number(value.get("z"))
    )


def _frame(rows: list[dict[str, Any]], schema: dict[str, Any]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=schema) if rows else pl.DataFrame(schema=schema)
