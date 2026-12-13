"""The player army models' inputs as the library had them in a game, checked against the
inputs their training would have built from the same game's replay and state export.

With the AI option ``log_inputs=on`` the controller of ``army_control=player``
(``ai/native/PlayerController.cpp``) logs the clock's inputs of every interval
(``control_clock_inputs``) and, for every gesture, those of the trees that choose its units
and of the network that places them (``control_move_inputs``): every candidate's id, the
full rows of a few, the sums and missing values of each input over all of them, the
destination's group and per-unit features, and the battlefield grid's cells.

`compare_game` builds the same inputs with the code the models were trained with
(`tools.army_clock`, `tools.army_clock_roster`, `tools.forecast_army_clock.features` for the
clock; `tools.army_selection.examples` for the trees; `tools.army_map_orders.points`,
`tools.army_visibility.battlefield`, `tools.army_starts.game_starts` and
`tools.army_map_data.pack` for the destination). Its packets are the AI's own commands in
the replay, which the training's tables leave out: the MOVE and FIGHT packets to the team's
army units, each at the frame the controller decided it (``control_decision`` lists the
units of each gesture, in the order the governor sends them), a formation when it reaches
more than one unit. The unit types are those of the army table
(`reason8.analysis.army.OUT`), the timelines those of the state export
(`reason8.context.entities.game_timelines`).

Values within `TOLERANCE` (relative) and `ABSOLUTE_TOLERANCE` are the same. Each part counts
the moments compared and, per input, the moments where it differs, with the first such
moment's values.
"""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import polars as pl

from reason8.analysis import army as analysis
from reason8.analysis import unit_classes as classes
from reason8.army.orders import orders_of
from reason8.bot.events import Event
from reason8.context import army as context_army
from reason8.context import builders, entities, team_views_sql, views_sql
from reason8.headless import tables
from reason8.paths import data_dir
from tools.army_clock import WIDTH, windows
from tools.army_clock_roster import attach
from tools.army_map_data import pack
from tools.army_map_orders import points
from tools.army_selection import END, GAME_SPEED, HISTORY, KEY, STATE, STEP, examples
from tools.army_selection import SQL as SELECTION_SQL
from tools.army_starts import game_starts
from tools.army_visibility import SQL as VISIBILITY_SQL
from tools.army_visibility import battlefield, moments
from tools.forecast_army_clock import features

#: The game every table of the check is keyed by.
MATCH = 0
#: Inputs within this, relative, plus `ABSOLUTE_TOLERANCE` are the same: the library computes
#: in single precision, the training's code partly in double.
TOLERANCE = 1e-4
ABSOLUTE_TOLERANCE = 1e-3
CLOCK_INPUTS = (
    "start",
    "moved",
    "fought",
    "attacked",
    "formation",
    "queued",
    "same",
    "shared",
    "updates",
    "orders",
    "size",
    "spacing",
    "last_size",
    "last_frame",
    "last_move_frame",
    "dx",
    "dz",
    "no_command",
    "no_move",
    "finished",
    "unfinished",
    "arrivals",
    "departures",
    "completions",
    "since_arrival",
    "since_completion",
)
GROUP = (
    "cell_width",
    "cell_depth",
    "anchor_x",
    "anchor_z",
    "current_x",
    "current_z",
    "home_x",
    "home_z",
    "previous_x",
    "previous_z",
)
DESTINATION_FEATURES = (
    "frame",
    "gap",
    "recipients",
    "previous_size",
    "shift",
    "formation",
    "orders",
    "repeat",
    "health",
    "finished_age",
    "speed",
    "range",
    "metal",
    "elapsed",
    "no_elapsed",
    "position_x",
    "position_z",
    "earlier_x",
    "earlier_z",
    "movement_x",
    "movement_z",
    "to_earlier_x",
    "to_earlier_z",
    "previous_x",
    "previous_z",
)
SELECTED_INPUTS = (
    "gap",
    "previous_size",
    "shift",
    "formation",
    "orders",
    "repeat",
    "finished_age",
    "health",
    "speed",
    "range",
    "metal",
    "x",
    "z",
)
#: The command ids of MOVE and FIGHT, as the replay numbers them.
MOVE_ID = 10
FIGHT_ID = 16
#: A logged order's place and its packet's are the same within this: the replay keeps the
#: places as 32-bit floats, and the margin only absorbs their rounding.
PLACE_TOLERANCE = 0.05
#: The most mismatching moments kept per part, to show.
EXAMPLES = 3


def compare_game(
    lines_by_team: Mapping[int, Sequence[Event]],
    state: Path,
    replay: Path,
    data: Path | None = None,
) -> dict[int, dict[str, Any]]:
    """For every team whose controller logged its inputs, how they compare with the ones
    built from the state export `state` and the replay `replay`."""
    by_team = {
        team: list(lines)
        for team, lines in sorted(lines_by_team.items())
        if any(event.kind == "control_clock_inputs" for event in lines)
    }
    if not by_team:
        return {}
    game = ControlGame(state, replay, data or data_dir())
    return {team: game.compare(team, lines) for team, lines in by_team.items()}


class ControlGame:
    """One game's state, replay and unit types, for building the models' inputs."""

    def __init__(self, state: Path, replay: Path, data: Path):
        from reason8.replays.parse import default_parser, parse_replay
        from reason8.replays.replay import Replay
        from reason8.replays.tables import replay_tables

        found = tables.read_game(state)
        rows = found["game"]
        self.span = int(rows["last_frame"][0])
        self.timelines = entities.game_timelines(found, match_id=MATCH, format_8=True)
        self.events = found["events"]
        self.teams = pl.DataFrame(
            [
                {"team": row["team"], "ally_team": row["ally_team"]}
                for row in rows["teams"][0]
                if not row.get("gaia")
            ],
            schema={"team": pl.Int16, "ally_team": pl.Int16},
        ).with_columns(
            pl.lit(MATCH, pl.Int64).alias("match_id"),
            pl.lit(int(rows["map_x"][0]), pl.Int32).alias("map_x"),
            pl.lit(int(rows["map_z"][0]), pl.Int32).alias("map_z"),
        )
        unit_types = pl.read_parquet(data / analysis.OUT / "unit_classes.parquet")
        self.types = unit_types.filter(pl.col("class").is_in(classes.ARMY)).select(
            "unit_def", "class", "metal", "range", "speed"
        )
        self.commanders = unit_types.filter(pl.col("class") == classes.COMMANDER)[
            "unit_def"
        ].to_list()
        document, _ = parse_replay(default_parser(), replay)
        self.header = Replay(document)
        replayed = replay_tables(self.header, rows["replay"][0])
        self.commands = builders.command_units(
            replayed["commands"].lazy(), replayed["selections"].lazy()
        ).collect()

    def compare(self, team: int, lines: Sequence[Event]) -> dict[str, Any]:
        decisions = [event for event in lines if event.kind == "control_decision" and event.given]
        packets, matched = self.packets(team, decisions)
        with views_sql.temporary_database(threads=4) as connection, TemporaryDirectory() as temp:
            for name in ("units", "positions", "sight"):
                path = Path(temp) / f"{name}.parquet"
                self.timelines[name].write_parquet(path)
                connection.execute(f"set variable {name}_file = ?", [str(path)])
            connection.execute("set variable game = ?", [MATCH])
            connection.execute("set variable end_frame = ?", [END])
            connection.execute("set variable second = ?", [GAME_SPEED])
            clock = self.compare_clock(connection, team, packets, lines)
            selection, destination = self.compare_moves(connection, team, packets, lines)
        return {
            "gestures": len(decisions),
            **matched,
            "clock": clock,
            "selection": selection,
            "destination": destination,
            "mismatches": clock["mismatches"] + selection["mismatches"] + destination["mismatches"],
        }

    def packets(self, team: int, decisions: Sequence[Event]) -> tuple[pl.DataFrame, dict]:
        """The orders the controller logged as the training's order table has the packets of
        a player: at the frame of the decision, a formation when they reach more than one
        unit. Also how they compare with the AI's packets in the replay."""
        rows = []
        for decision in decisions:
            origin = context_army.FORMATION if len(decision.units) > 1 else context_army.CLICKED
            for index, unit in enumerate(decision.units):
                x, z = decision.points[2 * index], decision.points[2 * index + 1]
                rows.append(
                    {
                        "frame": decision.frame,
                        "team": team,
                        "command": "FIGHT" if decision.command == "fight" else "MOVE",
                        "params": [float(x), 0.0, float(z)],
                        "targets": [unit],
                        "origin": origin,
                    }
                )
        sent = self.commands.filter(
            pl.col("via").cast(pl.String).str.starts_with("AI"),
            pl.col("team") == team,
            pl.col("command").is_in(["MOVE", "FIGHT"]),
        )
        schema = self.commands.schema
        columns = {name: schema[name] for name in ("frame", "team", "command", "params", "targets")}
        manual = pl.DataFrame(rows, schema=columns | {"origin": pl.String})
        manual = manual.with_columns(
            pl.int_range(pl.len(), dtype=schema["seq"]).alias("seq"),
            pl.lit(sent["player"].first() if len(sent) else 0, schema["player"]).alias("player"),
            pl.lit("AICOMMAND").cast(schema["via"]).alias("via"),
            pl.lit(sent["ai"].first() if len(sent) else None, schema["ai"]).alias("ai"),
            pl.when(pl.col("command") == "FIGHT")
            .then(pl.lit(FIGHT_ID))
            .otherwise(pl.lit(MOVE_ID))
            .cast(schema["command_id"])
            .alias("command_id"),
            pl.lit(0, schema["options"]).alias("options"),
            pl.lit(False).alias("inserted"),
            pl.lit(None, schema["insert_options"]).alias("insert_options"),
            pl.lit(None, schema["insert_position"]).alias("insert_position"),
            pl.lit(False).alias("shift"),
        )
        orders = orders_of(manual, self.timelines["units"], self.types["unit_def"].to_list())
        orders = orders.with_columns(
            pl.lit(MATCH, pl.Int64).alias("match_id"), pl.lit("check").alias("split")
        )
        return orders, self.sent(team, manual, sent)

    def sent(self, team: int, orders: pl.DataFrame, packets: pl.DataFrame) -> dict[str, int]:
        """How many logged orders the replay has, in order, at their place: the governor sends
        an order when it frees an action and drops one a newer order of the unit replaces."""
        army = set(
            self.timelines["units"].filter(
                pl.col("team") == team, pl.col("unit_def").is_in(self.types["unit_def"].implode())
            )["unit_id"]
        )
        waiting: dict[int, deque] = defaultdict(deque)
        for frame, command, (x, _, z), (unit,) in orders.select(
            "frame", "command", "params", "targets"
        ).iter_rows():
            waiting[unit].append((frame, command, x, z))
        found = {"orders": len(orders), "sent": 0, "replaced": 0, "unexplained_packets": 0}
        for frame, command, params, targets in (
            packets.sort("seq").select("frame", "command", "params", "targets").iter_rows()
        ):
            units = list(targets or [])
            queue = waiting.get(units[0]) if len(units) == 1 else None
            while queue and queue[0][0] <= frame and not same_order(queue[0], command, params):
                queue.popleft()
                found["replaced"] += 1
            if queue and queue[0][0] <= frame:
                queue.popleft()
                found["sent"] += 1
            elif any(unit in army for unit in units):
                found["unexplained_packets"] += 1
        found["not_sent"] = sum(len(queue) for queue in waiting.values())
        return found

    def compare_clock(self, connection, team: int, packets, lines) -> dict[str, Any]:
        logged = [event for event in lines if event.kind == "control_clock_inputs"]
        end = min(END, (self.span // WIDTH) * WIDTH)
        rows = windows(connection, packets, pl.DataFrame({"team": [team]}), end=end)
        army = self.types["unit_def"].implode()
        lives = self.timelines["units"].filter(
            pl.col("unit_def").is_in(army), pl.col("moves"), pl.col("from_frame") < END
        )
        views_sql.table_of(
            connection, "lives", lives.select("team", "from_frame", "finished_frame", "until_frame")
        )
        rows = attach(connection, rows).sort("start")
        built = dict(zip(rows["start"].to_list(), features(rows, roster=True), strict=True))
        return compare_rows(
            ((event.frame, event.inputs, built.get(event.frame)) for event in logged),
            CLOCK_INPUTS,
        )

    def compare_moves(self, connection, team: int, packets, lines) -> tuple[dict, dict]:
        logged = {event.frame: event for event in lines if event.kind == "control_move_inputs"}
        commands = {
            event.frame: event.command for event in lines if event.kind == "control_decision"
        }
        connection.execute((SELECTION_SQL / "timelines.sql").read_text())
        views_sql.table_of(connection, "types", self.types)
        steps, rows = examples(connection, packets.filter(pl.col("player_slot") == team))
        rows = rows.join(steps.select("player_slot", "step_index", "frame"), on=STEP)
        names = (*HISTORY, *STATE)
        selection = []
        for frame, event in sorted(logged.items()):
            built = rows.filter(pl.col("frame") == frame).sort("unit_id")
            selection.append((frame, event, built, commands.get(frame)))
        compared = compare_selection(selection, names)
        destination = self.compare_destination(connection, team, packets, rows, logged)
        return compared, destination

    def compare_destination(self, connection, team, packets, rows, logged) -> dict[str, Any]:
        # the columns `tools.army_map_orders.inputs` gives `points`
        selected = rows.filter(pl.col("selected")).select(
            pl.lit(MATCH, pl.Int64).alias("match_id"),
            *STEP,
            "unit_id",
            pl.col("frame").cast(pl.Int32),
            *SELECTED_INPUTS,
        )
        if selected.is_empty():
            return empty_part()
        own = packets.filter(pl.col("player_slot") == team)
        table = points(connection, selected, own)
        team_views_sql.set_numbering(connection, [], [])
        connection.execute((VISIBILITY_SQL / "timelines.sql").read_text())
        decisions = moments(own)
        visible_grid = battlefield(connection, decisions, self.teams)
        visible = {
            "player_slot": decisions["team"].to_numpy(),
            "frame": decisions["state_frame"].to_numpy() + 1,
            "grid": visible_grid,
        }
        try:
            starts = game_starts(
                MATCH, self.header, self.teams, self.events.lazy(), self.commanders
            ).filter(pl.col("player_slot") == team)
        except ValueError as error:
            # a map or layout the map list does not have: the game plays without public
            # starts, which the training never built
            return {**empty_part(), "not_checked": str(error)}
        packed = pack(
            table.sort(*KEY, "unit_id"),
            visible,
            starts,
            self.teams.select("map_x", "map_z").row(0),
        )
        first = table.sort(*KEY, "unit_id").select(pl.struct(KEY).is_first_distinct())
        frames = table.sort(*KEY, "unit_id").filter(first.to_series())["frame"].to_list()
        offsets = np.r_[0, np.cumsum(packed["counts"])]
        moments_compared = []
        for index, frame in enumerate(frames):
            event = logged.get(frame)
            if event is None:
                continue
            units = slice(offsets[index], offsets[index + 1])
            moments_compared.append(
                (
                    frame,
                    event,
                    packed["group"][index],
                    packed["features"][units],
                    packed["grid"][index],
                )
            )
        return compare_destination_moments(moments_compared)


def same_order(order: tuple[int, str, float, float], command: str, params: Sequence) -> bool:
    _, logged_command, x, z = order
    return (
        logged_command == command
        and abs(x - params[0]) <= PLACE_TOLERANCE
        and abs(z - params[2]) <= PLACE_TOLERANCE
    )


def same(logged: float | None, built: float | None) -> bool:
    if logged is None or built is None:
        return logged is None and built is None
    if np.isnan(logged) or np.isnan(built):
        return bool(np.isnan(logged) and np.isnan(built))
    return abs(logged - built) <= ABSOLUTE_TOLERANCE + TOLERANCE * abs(built)


def empty_part() -> dict[str, Any]:
    return {"compared": 0, "mismatches": 0, "by_input": {}, "examples": []}


def compare_rows(
    moments: Iterable[tuple[int, Sequence[float], Sequence[float] | None]], names: Sequence[str]
) -> dict[str, Any]:
    """Moments of logged and built values: how many were compared, how many of them differ
    in any value, and per input name in how many it differs."""
    part = empty_part() | {"not_built": 0}
    for frame, logged, built in moments:
        if built is None:
            part["not_built"] += 1
            continue
        part["compared"] += 1
        differing = {
            name: (float(logged[index]), float(built[index]))
            for index, name in enumerate(names)
            if not same(float(logged[index]), float(built[index]))
        }
        add_differences(part, frame, differing)
    return part


def add_differences(part: dict[str, Any], frame: int, differing: Mapping[str, Any]) -> None:
    if not differing:
        return
    part["mismatches"] += 1
    for name in differing:
        part["by_input"][name] = part["by_input"].get(name, 0) + 1
    if len(part["examples"]) < EXAMPLES:
        part["examples"].append({"frame": frame, "logged_built": dict(differing)})


def compare_selection(moments, names: Sequence[str]) -> dict[str, Any]:
    """The trees' inputs: per logged gesture the candidates, the sums and missing values of
    every input and the logged rows, against the rows built for the step at its frame."""
    part = empty_part() | {"fights": 0, "not_built": 0}
    for frame, event, built, command in moments:
        if command == "fight":
            part["fights"] += 1  # the training built inputs for MOVE steps only
            continue
        if built.is_empty():
            part["not_built"] += 1
            continue
        part["compared"] += 1
        differing: dict[str, Any] = {}
        ids = built["unit_id"].to_list()
        if list(event.candidates) != ids:
            differing["candidates"] = (list(event.candidates), ids)
        values = built.select(names).to_numpy().astype(np.float64)
        sums = np.nansum(values, axis=0)
        missing = np.isnan(values).sum(axis=0)
        for index, name in enumerate(names):
            if not same(float(event.sums[index]), float(sums[index])):
                differing[f"sum:{name}"] = (float(event.sums[index]), float(sums[index]))
            if int(event.missing[index]) != int(missing[index]):
                differing[f"missing:{name}"] = (int(event.missing[index]), int(missing[index]))
        by_unit = dict(zip(ids, values, strict=True))
        for row in event.rows or []:
            expected = by_unit.get(row["unit"])
            if expected is None:
                continue
            for index, name in enumerate(names):
                if not same(float_or_nan(row["row"][index]), float(expected[index])):
                    differing.setdefault(
                        name, (float_or_nan(row["row"][index]), float(expected[index]))
                    )
        add_differences(part, frame, differing)
    return part


def float_or_nan(value: Any) -> float:
    return float("nan") if value is None else float(value)


def compare_destination_moments(moments) -> dict[str, Any]:
    """The network's inputs: the group's values, every unit's features and the grid."""
    part = empty_part()
    for frame, event, group, unit_features, grid in moments:
        part["compared"] += 1
        differing: dict[str, Any] = {}
        for index, name in enumerate(GROUP):
            if not same(float(event.group[index]), float(group[index])):
                differing[f"group:{name}"] = (float(event.group[index]), float(group[index]))
        logged_features = np.asarray(event.features, dtype=np.float64).reshape(
            -1, len(DESTINATION_FEATURES)
        )
        if logged_features.shape != unit_features.shape:
            differing["units"] = (len(logged_features), len(unit_features))
        else:
            for index, name in enumerate(DESTINATION_FEATURES):
                for unit in range(len(unit_features)):
                    if not same(
                        float(logged_features[unit, index]), float(unit_features[unit, index])
                    ):
                        differing[name] = (
                            float(logged_features[unit, index]),
                            float(unit_features[unit, index]),
                        )
                        break
        logged_grid = np.zeros_like(grid)
        for channel, row, column, units in event.grid or []:
            logged_grid[channel, row, column] = units
        for channel in np.flatnonzero((logged_grid != grid).any(axis=(1, 2))):
            differing[f"grid:{channel}"] = (
                int(logged_grid[channel].sum()),
                int(grid[channel].sum()),
            )
        add_differences(part, frame, differing)
    return part
