"""The army's missions of one game, read from the bot's event files.

A mission is the job the player gives the army: one main target, kept from the
decision that chose it to the decision that leaves it. The games of the present general
have no main target, so `approximate_missions` approximates one: a decision's target is
the cell it sends most units to, and a mission lasts while that cell stays within a cell
of the mission's first one. This is how the plan measured missions before the rebuild; it
cannot tell a target the player held from one it merely kept choosing. It refuses a game
of the rebuilt general, which logs its draws and holds: those are read another way.

Every mission has a ``status`` (`STATUSES`): only those of `SCORED` are complete examples.
The units sent are those ordered, during the mission, to a cell within a cell of the
target: the player's orders name a cell of the library's grid, not a place.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import polars as pl

from reason8.analysis import threat_outcomes
from reason8.bot import events

#: The library's grid (`GeneralInputs.h`): map units per cell, and cells per side. Cells are
#: numbered row by row, flipped so that the player's start lies in the low corner.
CELL = 1024
SIDE = 12
#: Two cells this many cells apart or fewer, on either axis, are the same target.
SAME_TARGET_CELLS = 1
DECISION = "general_decision"
MISSION_END = "general_mission"
#: Fights under way when a mission ends count this long after it, the rule by which threats
#: close; the plan's next draw of the team waits as long.
TAIL_SECONDS = threat_outcomes.AFTER_SECONDS

#: How a mission ended, a closed set: ``approximate``, a mission of the present general
#: (`approximate_missions`). The plan's drawn missions add the statuses of an incomplete
#: draw, which the scoring refuses as it refuses any status outside `SCORED`; the plan's
#: ``complete`` drawn mission is scored.
STATUSES = (
    "approximate",
    "complete",
    "game_end",
    "unreleased",
    "held_after_release",
    "inside_tail",
)
#: The missions that are complete examples, scored.
SCORED = ("approximate", "complete")

MISSION_SCHEMA = {
    "team": pl.Int32,
    "mission": pl.Int64,
    "start_frame": pl.Int64,
    "end_frame": pl.Int64,
    "target_cell": pl.Int32,
    "target_x": pl.Float64,
    "target_z": pl.Float64,
    "source": pl.String,  # approximate
    "status": pl.String,  # one of STATUSES
}
UNIT_SCHEMA = {"team": pl.Int32, "mission": pl.Int64, "unit_id": pl.Int64, "sent_frame": pl.Int64}


@dataclass(frozen=True, kw_only=True)
class Missions:
    """A game's missions (`MISSION_SCHEMA`) and the units sent in each (`UNIT_SCHEMA`), with
    how they were found: ``approximate``."""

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
    """The lines of an evaluation game's event files that the mission readers need."""
    paths = events.event_files(game_dir / "run")
    return read_lines(paths, (DECISION, MISSION_END))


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
    missions."""
    logged = sum(
        "mission" in line or "drawn" in line or "target_change" in line
        for line in lines
        if line["kind"] == DECISION
    )
    if logged or any(line["kind"] == MISSION_END for line in lines):
        raise ValueError(
            f"{logged} decisions log the rebuilt general's fields: not a game of the present "
            "general"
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
    }


def _closed(mission: dict[str, Any], frame: int, ending: str) -> dict[str, Any]:
    """`mission` ended at `frame`; a status found before stays."""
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


def _frame(rows: list[dict[str, Any]], schema: dict[str, Any]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=schema) if rows else pl.DataFrame(schema=schema)
