"""Export how many units a factory order makes: ai/Reason8/factory_counts.json.

Usage::

    uv run reason8 bot export-factory-counts

A player's order in a factory queues one unit, or 5 with shift, 20 with ctrl, 100 with
both, and removes units with a right click; they queue construction units one at a time
and fighters by the five. The models learned which orders players give, one row per order,
not how many units each makes, so a bot that makes one unit per order makes the players'
share of orders, not of units: twice their builders and too few fighters. The bot gives a
factory order with the number of units players' orders of that unit type make, drawn from
this table (``ai/native/FactoryCounts.h``).

How many units an order makes is measured in the re-simulated games, per row of the
decision table, the thing the models learned to predict: players remove most of what they
queue by the 20 or 100, and a factory that dies makes nothing more. `attribute` replays
each factory's queue for each unit type: an order row puts the units its click queued at
the back, a removal takes units off the back, and each unit the factory started (the state
export's ``created`` events with that factory as the builder) comes off the front, so it
belongs to the row that queued it. A factory destroyed or given to another team takes its
queue with it, so a later unit that gets its id starts empty. A row is never credited
more than its click queued; a burst of clicks, several rows, shares its units row by row;
and a unit started with nothing of its type queued (a factory on repeat, which queues a
unit again after making it, or an order the table does not have) belongs to no row and is
left out of the means.
The table holds, per unit type and phase of the game (`PHASES`, by the row's time), the
mean units made per row (`units_per_order`), at most `MAX_MEAN`. A unit type with fewer
than `MIN_ORDERS` rows in a phase takes its class's (builder, fighter or scout and land,
air or sea, as `reason8.evaluation.breakdown` tells them). Rows in the last
`LAST_ORDERS_EXCLUDED` seconds before the end of a game's state are left out of the means:
what they would make comes after the state ends.

`held_out_check` tells whether the table does what it is for: drawing its count for every
factory row of held-out games reproduces the shares of builders, fighters and scouts the
players' factories made there.

Every number is an aggregate over many players; nothing names a player or a game.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping
from pathlib import Path

import polars as pl

from reason8.context.table import NAME as DECISION_TABLE
from reason8.context.table import STATE_AREA, state_dir
from reason8.paths import REPO_ROOT, data_dir

DEFAULT_OUT = REPO_ROOT / "ai" / "Reason8" / "factory_counts.json"
SPLITS = ("train", "validation", "test")
#: The phases of the game the counts are measured by, as the end of each in seconds; the
#: bot keeps the last one after it.
PHASES = (300, 600, 900, 1200)
#: The least orders of a unit type in a phase for it to have its own mean.
MIN_ORDERS = 200
#: Orders this close to the end of a game's orders make units after the table ends.
LAST_ORDERS_EXCLUDED = 180
#: The most units per row the table keeps (the library clamps to the same).
MAX_MEAN = 100.0
GAME_SPEED = 30
CLASSES = ("builder", "fighter", "scout")


def phase_of(seconds: pl.Expr) -> pl.Expr:
    """The index of the phase (`PHASES`) a time in seconds falls in; the last after it."""
    phase = pl.lit(len(PHASES) - 1)
    for index in reversed(range(len(PHASES))):
        phase = pl.when(seconds < PHASES[index]).then(pl.lit(index)).otherwise(phase)
    return phase.cast(pl.Int8)


def factory_orders(context: Path) -> pl.LazyFrame:
    """Every order that queues or removes units in a factory, from the decision table's
    splits: the game, its split, the factory, the unit type, its count (negative for a
    removal), frame and whether the factory was on repeat."""
    return pl.concat(
        [
            pl.scan_parquet(context / f"{split}.parquet")
            .filter(
                pl.col("builder_kind") == "factory",
                pl.col("kind") == "factory",
                pl.col("count") != 0,
            )
            .select(
                "replay",
                pl.lit(split).alias("split"),
                pl.col("builder_id").cast(pl.Int64),
                "unit",
                "count",
                "frame",
                pl.col("repeat").fill_null(False),
            )
            for split in SPLITS
            if (context / f"{split}.parquet").is_file()
        ]
    )


def created_units(state: Path, replays: set[str]) -> pl.DataFrame:
    """Units the re-simulated games' state export saw created by a builder: game, frame,
    unit type and builder."""
    from reason8.headless import tables as state_tables
    from reason8.paths import find_files

    paths = find_files(state, "*.events.parquet")
    return (
        state_tables.scan_files(paths, "events")
        .filter(pl.col("kind") == "created", pl.col("builder") >= 0)
        .select(
            pl.col("replay").cast(pl.String),
            "frame",
            pl.col("unit_def").cast(pl.String).alias("unit"),
            pl.col("builder").cast(pl.Int64),
        )
        .filter(pl.col("replay").is_in(replays))
        .collect()
    )


def factories_gone(state: Path, replays: set[str]) -> pl.DataFrame:
    """When units of the re-simulated games were destroyed or given to another team: game,
    unit (``builder``, as the factories' ids are matched) and frame. A factory's queue goes
    with it."""
    from reason8.headless import tables as state_tables
    from reason8.paths import find_files

    paths = find_files(state, "*.events.parquet")
    return (
        state_tables.scan_files(paths, "events")
        .filter(pl.col("kind").is_in(["destroyed", "given"]))
        .select(
            pl.col("replay").cast(pl.String),
            "frame",
            pl.col("unit_id").cast(pl.Int64).alias("builder"),
        )
        .filter(pl.col("replay").is_in(replays))
        .collect()
    )


def attribute(
    orders: pl.DataFrame, created: pl.DataFrame, gone: pl.DataFrame | None = None
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """(the order rows of `orders` that queue units, with ``made``: how many units their
    factory started of what they queued, and ``end``: the replay's last created frame;
    the units the factories started that belong to no row). `gone` (game, ``builder``,
    frame) empties a factory's queue when it is destroyed or given away, so that rows
    left in it are not credited with the units of a later unit that gets its id. See the
    module docstring."""
    from collections import deque

    orders = orders.with_row_index("row")
    factories = orders.select("replay", pl.col("builder_id").alias("builder")).unique()
    created = created.join(factories, on=["replay", "builder"]).with_row_index("unit_row")
    ends = created.group_by("replay").agg(pl.col("frame").max().alias("end"))
    # one stream per factory and unit type: orders before units started in the same
    # frame, the factory's end after both
    queued_types = orders.select("replay", pl.col("builder_id").alias("builder"), "unit").unique()
    ends_of_queues = (
        gone.join(queued_types, on=["replay", "builder"]).select(
            "replay",
            "builder",
            "unit",
            "frame",
            pl.lit(2, pl.Int8).alias("order_first"),
            pl.lit(-1, pl.Int64).alias("id"),
            pl.lit(0, pl.Int64).alias("count"),
        )
        if gone is not None
        else None
    )
    stream = pl.concat(
        [
            orders.select(
                "replay",
                pl.col("builder_id").alias("builder"),
                "unit",
                "frame",
                pl.lit(0, pl.Int8).alias("order_first"),
                pl.col("row").cast(pl.Int64).alias("id"),
                pl.col("count").cast(pl.Int64),
            ),
            created.select(
                "replay",
                "builder",
                "unit",
                "frame",
                pl.lit(1, pl.Int8).alias("order_first"),
                pl.col("unit_row").cast(pl.Int64).alias("id"),
                pl.lit(0, pl.Int64).alias("count"),
            ),
            *([ends_of_queues] if ends_of_queues is not None else []),
        ]
    ).sort("replay", "builder", "unit", "frame", "order_first", "id")
    made = [0] * orders.height
    loose: list[int] = []
    queue: deque = deque()
    key = None
    for replay, builder, unit, _, event, identifier, count in stream.iter_rows():
        if (replay, builder, unit) != key:
            key = (replay, builder, unit)
            queue.clear()
        if event == 2:  # the factory was destroyed or given away: its queue is gone
            queue.clear()
            continue
        if event == 0:
            if count > 0:
                queue.append([identifier, count])
                continue
            to_remove = -count  # a removal takes units off the back
            while to_remove and queue:
                taken = min(to_remove, queue[-1][1])
                queue[-1][1] -= taken
                to_remove -= taken
                if queue[-1][1] == 0:
                    queue.pop()
            continue
        if not queue:
            loose.append(identifier)
            continue
        made[queue[0][0]] += 1
        queue[0][1] -= 1
        if queue[0][1] == 0:
            queue.popleft()
    rows = (
        orders.with_columns(pl.Series("made", made, dtype=pl.Int32))
        .filter(pl.col("count") > 0)
        .join(ends, on="replay", how="left")
        .drop("row")
    )
    unattributed = created.filter(pl.col("unit_row").is_in(loose)).drop("unit_row")
    return rows, unattributed


def units_per_order(made: pl.DataFrame, kinds: pl.DataFrame) -> dict[str, list[float]]:
    """Mean units made per order, per unit type and phase (`PHASES`); a phase with fewer
    than `MIN_ORDERS` orders of the type takes its class's (`kinds`: ``unit``, ``kind``,
    ``domain``), and a class with none the whole phase's. Rounded to 0.01, at least 1."""
    measured = made.filter(
        pl.col("frame") <= pl.col("end") - LAST_ORDERS_EXCLUDED * GAME_SPEED
    ).with_columns(phase=phase_of(pl.col("frame") / GAME_SPEED))
    measured = measured.join(kinds.select("unit", "kind", "domain"), on="unit", how="left")
    by_unit = measured.group_by("unit", "phase").agg(pl.len().alias("orders"), pl.col("made").sum())
    by_class = measured.group_by("kind", "domain", "phase").agg(
        pl.len().alias("orders"), pl.col("made").sum()
    )
    by_phase = measured.group_by("phase").agg(pl.len().alias("orders"), pl.col("made").sum())

    def mean(rows: pl.DataFrame) -> float | None:
        if rows.height == 0 or rows["orders"][0] < MIN_ORDERS:
            return None
        return rows["made"][0] / rows["orders"][0]

    class_of = {row["unit"]: (row["kind"], row["domain"]) for row in kinds.iter_rows(named=True)}
    table: dict[str, list[float]] = {}
    for unit in sorted(measured["unit"].unique().to_list()):
        kind, domain = class_of.get(unit, (None, None))
        values = []
        for phase in range(len(PHASES)):
            found = mean(by_unit.filter(pl.col("unit") == unit, pl.col("phase") == phase))
            if found is None:
                found = mean(
                    by_class.filter(
                        pl.col("kind").eq_missing(kind),
                        pl.col("domain").eq_missing(domain),
                        pl.col("phase") == phase,
                    )
                )
            if found is None:
                found = mean(by_phase.filter(pl.col("phase") == phase)) or 1.0
            values.append(round(min(max(found, 1.0), MAX_MEAN), 2))
        table[unit] = values
    return table


def mean_for(table: Mapping[str, list[float]], unit: str, seconds: float) -> float:
    """The table's mean for `unit` at `seconds`, as the library reads it: 1 for a unit
    type it does not have, the last phase after the last."""
    values = table.get(unit)
    if not values:
        return 1.0
    phase = 0
    while phase + 1 < len(PHASES) and seconds >= PHASES[phase]:
        phase += 1
    return values[min(phase, len(values) - 1)]


def held_out_check(
    rows: pl.DataFrame,
    unattributed: pl.DataFrame,
    kinds: pl.DataFrame,
    table: Mapping[str, list[float]],
    split: str = "test",
    until_seconds: int = 600,
) -> dict:
    """On the games of `split`, per class (builder, fighter, scout), the share of the units
    the players' factories started before `until_seconds` (every unit, a row's or not), and
    the share the table predicts by drawing its count for every factory row before then;
    the share of the units that belong to no row, and of the rows made on repeat."""
    kind_of = kinds.select("unit", "kind")
    games = rows.filter(pl.col("split") == split)
    replays = games["replay"].unique().to_list()
    early_rows = games.filter(pl.col("frame") < until_seconds * GAME_SPEED).join(
        kind_of, on="unit", how="left"
    )
    predicted = early_rows.with_columns(
        pl.struct("unit", "frame")
        .map_elements(
            lambda row: mean_for(table, row["unit"], row["frame"] / GAME_SPEED),
            return_dtype=pl.Float64,
        )
        .alias("predicted")
    )
    loose = unattributed.filter(
        pl.col("replay").is_in(replays), pl.col("frame") < until_seconds * GAME_SPEED
    )
    actual = pl.concat(
        [
            early_rows.select("kind", pl.col("made").cast(pl.Float64).alias("units")),
            loose.join(kind_of, on="unit", how="left").select("kind", pl.lit(1.0).alias("units")),
        ]
    )

    def by_class(frame: pl.DataFrame, column: str) -> dict[str, float]:
        total = frame[column].sum()
        return {
            kind: round(frame.filter(pl.col("kind") == kind)[column].sum() / total, 3)
            if total
            else 0.0
            for kind in CLASSES
        }

    total = actual["units"].sum()
    return {
        "split": split,
        "until_seconds": until_seconds,
        "rows": early_rows.height,
        "orders": by_class(early_rows.with_columns(pl.lit(1.0).alias("one")), "one"),
        "made_by_players": by_class(actual, "units"),
        "predicted": by_class(predicted, "predicted"),
        "units_of_no_row": round(loose.height / total, 3) if total else 0.0,
        "rows_on_repeat": round(early_rows["repeat"].mean(), 4) if early_rows.height else 0.0,
    }


def export(
    rows: pl.DataFrame, unattributed: pl.DataFrame, kinds: pl.DataFrame, source: str
) -> dict:
    """The factory counts file: the table from every split, and the held-out check of a
    table made without the test games."""
    without_test = units_per_order(rows.filter(pl.col("split") != "test"), kinds)
    return {
        "comment": (
            "Generated by `reason8 bot export-factory-counts` from the factory orders of "
            f"{source} and the units their factories started in the re-simulated games: mean "
            "units a row of the decision table made, by unit type and phase. Do not edit."
        ),
        "phases_until_seconds": list(PHASES),
        "orders": rows.height,
        "held_out_check": held_out_check(rows, unattributed, kinds, without_test),
        "units_per_order": units_per_order(rows, kinds),
    }


def unit_kinds(game_data: Path, game: str) -> pl.DataFrame:
    """unit, kind and domain of every unit type of a game version."""
    from reason8.evaluation.breakdown import kinds_table
    from reason8.game.unitdefs import game_unit_defs

    return kinds_table(game_unit_defs(game_data, game)).select(
        pl.col("unit_def").alias("unit"), "kind", "domain"
    )


def counts_text(counts: Mapping) -> str:
    """The table as our library reads it (``ai/native/FactoryCounts.h``): a line of the
    phases' ends in seconds, then one line per unit type with its mean per phase."""
    phases = [int(value) for value in counts.get("phases_until_seconds", [])]
    lines = [
        "# Generated by `reason8 bot build` from ai/Reason8/factory_counts.json. Do not edit.",
        "# Mean units a player's factory order makes, by unit type and phase of the game.",
        "phases " + " ".join(str(value) for value in phases),
    ]
    for unit, values in sorted((counts.get("units_per_order") or {}).items()):
        if not unit.replace("_", "").isalnum() or unit.lower() != unit:
            raise SystemExit(f"factory_counts.json: bad unit {unit!r}")
        if len(values) != len(phases):
            raise SystemExit(f"factory_counts.json: {unit} has {len(values)} phases")
        lines.append(unit + " " + " ".join(str(float(value)) for value in values))
    return "\n".join(lines) + "\n"


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--context",
        type=Path,
        help=f"the decision table (default: <data dir>/datasets/{DECISION_TABLE})",
    )
    parser.add_argument(
        "--state",
        type=Path,
        help=f"the re-simulated games' state (default: <data dir>/{STATE_AREA})",
    )
    parser.add_argument(
        "--game-data", type=Path, default=Path("data/bar"), help="the installed game content"
    )
    parser.add_argument(
        "--game",
        default="Beyond All Reason test-32018-ad135b9",
        help="the game version whose unit files give the classes",
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)


def run(args: argparse.Namespace) -> int:
    context = args.context or data_dir() / "datasets" / DECISION_TABLE
    state = args.state or state_dir()
    if not context.is_dir():
        raise SystemExit(f"no decision table at {context}: run `reason8 context build`")
    orders = factory_orders(context).collect()
    created = created_units(state, set(orders["replay"].unique().to_list()))
    print(f"{orders.height} factory orders, {created.height} units created", file=sys.stderr)
    replays = set(orders["replay"].unique().to_list())
    rows, unattributed = attribute(orders, created, factories_gone(state, replays))
    document = export(rows, unattributed, unit_kinds(args.game_data, args.game), context.name)
    print(json.dumps(document["held_out_check"], indent=2), file=sys.stderr)
    args.out.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    print(f"units per order of {len(document['units_per_order'])} unit types -> {args.out}")
    return 0
