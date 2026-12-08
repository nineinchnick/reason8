"""What a team has queued: units in its factories' queues and structures in its builders'.

A factory busy with a long queue, or on repeat, asks for no orders, and a builder carrying
out a shift-queued list of structures neither; what they will build next is the team's
plan, which a player sees in the factories' and builders' queue widgets. The decision
table's ``queued`` group (`reason8.context.table`) holds it for the state of each order:

``factory_queued_<type>``
    the units of each type in the team's factories' queues, the one under construction
    included, as the engine holds them;
``factory_queued_total``, ``factory_queued_constructors``
    their sum, and that of the construction units (builder kind ``construction``);
``factories_on_repeat``
    the team's finished factories on repeat with a queue: they cycle it for as long as it
    stays on;
``factories_empty``
    the team's finished factories with an empty queue;
``construction_queued_<type>``
    the structures of each type in the queues of the team's builders that are not
    factories (commanders, construction units and turrets), the one under construction
    included, each counted once however many builders have it (by type and place).

The types are those of the table's unit roles that a factory can make
(`factory_roles`), and that another builder can build (`construction_roles`), each list
with ``other`` last for the rest.

Builders' queues are in the state tables from format 8 (``queues``, written each time one
changes). Factories' are not: the export leaves them out, so they are played back from
the players' orders, as the engine plays them (``rts/Sim/Units/CommandAI/FactoryCAI.cpp``):

- an order adds its count of units (1, 5 with shift, 20 with ctrl, 100 with both) and a
  removal takes off as many as it says, but not more than are queued;
- a unit stays in the queue while it is under construction and leaves it when finished,
  unless the factory is on repeat, which puts it back at the end: a ``REPEAT`` command
  given while the factory builds its last unit keeps it cycling;
- a ``STOP`` leaves the build queue as it is (it clears the orders for the new units), and
  the queue and repeat go with a factory given to an allied team and are cleared when it
  goes to an enemy (``CUnit::ChangeTeamReset``), as when it is destroyed.

On the 20 first validation games of ``context_v4``, 99.998% of the 66,229 units the
factories started had their type in the queue played back this way (taking a unit off when
it is started instead left 17% without, nearly all on repeat), and at 93% of the 2,370
times a factory went idle its queue was empty (5% more were on repeat).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence

import polars as pl

from reason8.context import builders
from reason8.game.versions import current_unit_name
from reason8.openings.extract import unit_role

OTHER = "other"
FACTORY_PREFIX = "factory_queued_"
CONSTRUCTION_PREFIX = "construction_queued_"
FACTORY_TOTAL = "factory_queued_total"
FACTORY_CONSTRUCTORS = "factory_queued_constructors"
ON_REPEAT = "factories_on_repeat"
EMPTY = "factories_empty"
TOTALS = (FACTORY_TOTAL, FACTORY_CONSTRUCTORS, ON_REPEAT, EMPTY)
REPEAT_COMMAND = "REPEAT"
#: The decision table's ``kind`` of an order to a factory.
FACTORY_ORDER = "factory"


def type_of(unit: str) -> str:
    """A unit name as a type: today's name without its faction prefix."""
    return unit_role(current_unit_name(unit))


def _built_by(types: pl.DataFrame, factories: bool) -> set[str]:
    kind = pl.col("builder_kind") == builders.FACTORY
    options = types.filter(kind if factories else ~kind)["build_options"].explode().drop_nulls()
    return {type_of(name) for name in options.unique().to_list()}


def factory_roles(types: pl.DataFrame, roles: Sequence[str]) -> list[str]:
    """The `roles` (the table's unit types) a factory of `types` (the builder types) can
    make, in their order, then `OTHER`."""
    made = _built_by(types, factories=True)
    return [role for role in roles if role in made and role != OTHER] + [OTHER]


def construction_roles(types: pl.DataFrame, roles: Sequence[str]) -> list[str]:
    """The `roles` a builder of `types` that is not a factory can build, then `OTHER`."""
    built = _built_by(types, factories=False)
    return [role for role in roles if role in built and role != OTHER] + [OTHER]


def columns(factory: Sequence[str], construction: Sequence[str]) -> list[str]:
    """The columns of the ``queued`` group for the types `factory` and `construction`."""
    return [
        *(FACTORY_PREFIX + role for role in factory),
        *TOTALS,
        *(CONSTRUCTION_PREFIX + role for role in construction),
    ]


def _column(prefix: str, unit_type: str, roles: frozenset[str]) -> str:
    return prefix + (unit_type if unit_type in roles else OTHER)


def _constructor_types(types: pl.DataFrame) -> frozenset[str]:
    rows = types.filter(pl.col("builder_kind") == builders.CONSTRUCTION)
    return frozenset(type_of(name) for name in rows["builder_unit"].unique().to_list())


def _ally_teams(games: pl.DataFrame) -> dict[tuple[str, int], int]:
    teams = games.select("replay", "teams").explode("teams").unnest("teams")
    return {
        (replay, int(team)): int(ally)
        for replay, team, ally in teams.select("replay", "team", "ally_team").iter_rows()
    }


# --- factories


class _Factory:
    """A factory's queue, by type, and its settings, as `factory_amounts` plays them."""

    __slots__ = ("team", "finished", "repeat", "queue")

    def __init__(self, team: int) -> None:
        self.team = team
        self.finished = False
        self.repeat = False
        self.queue: Counter[str] = Counter()

    def values(self, roles: frozenset[str], constructors: frozenset[str]) -> Counter[str]:
        """What the factory adds to its team's columns."""
        found: Counter[str] = Counter()
        total = 0
        for unit_type, count in self.queue.items():
            if count > 0:
                found[_column(FACTORY_PREFIX, unit_type, roles)] += count
                total += count
                if unit_type in constructors:
                    found[FACTORY_CONSTRUCTORS] += count
        found[FACTORY_TOTAL] = total
        if self.finished:
            found[ON_REPEAT] = int(self.repeat and total > 0)
            found[EMPTY] = int(total == 0)
        return found


# The order of a factory's events within a frame: its own life first, then the orders it
# gets, then the units it finishes, then its death.
_LIFE, _ORDER, _BUILT, _DEATH = 0, 1, 2, 3


def factory_events(
    orders: pl.DataFrame,
    repeats: pl.DataFrame,
    events: pl.DataFrame,
    types: pl.DataFrame,
    games: pl.DataFrame,
) -> pl.DataFrame:
    """Everything that changes a factory's queue, in the order `factory_amounts` plays it:
    ``replay``, ``factory``, ``frame``, ``rank``, ``kind`` (``created``, ``finished``,
    ``given``, ``destroyed`` of the factory itself, ``order``, ``repeat``, ``built``: a
    unit it made finished), ``team``, ``unit_type`` and ``count``.

    `orders` are rows of the decision table's factory orders, one per factory each went to
    (``replay``, ``frame``, ``builder_id``, ``unit``, ``count``, below 0 a removal);
    `repeats` the ``REPEAT`` commands with the units they reached (``replay``, ``frame``,
    ``targets``, ``params``); `events` the state's ``events`` tables; `types` the builder
    types and `games` the games' versions (``replay``, ``game``)."""
    schema = {
        "replay": pl.String,
        "factory": pl.Int32,
        "frame": pl.Int32,
        "rank": pl.Int8,
        "kind": pl.String,
        "team": pl.Int32,
        "unit_type": pl.String,
        "count": pl.Int32,
    }
    events = events.with_columns(
        pl.col("replay").cast(pl.String),
        pl.col("kind").cast(pl.String),
        pl.col("unit_def").cast(pl.String),
    )
    factory_defs = (
        types.filter(pl.col("builder_kind") == builders.FACTORY)
        .select("game", "unit_def")
        .join(games.select("replay", "game"), on="game")
        .select("replay", "unit_def")
    )
    life = events.filter(pl.col("kind").is_in(["created", "finished", "given", "destroyed"])).join(
        factory_defs, on=["replay", "unit_def"]
    )
    parts = [
        life.select(
            "replay",
            pl.col("unit_id").alias("factory"),
            "frame",
            pl.when(pl.col("kind") == "destroyed")
            .then(pl.lit(_DEATH))
            .otherwise(pl.lit(_LIFE))
            .alias("rank"),
            "kind",
            "team",
            pl.lit(None, pl.String).alias("unit_type"),
            pl.lit(None, pl.Int32).alias("count"),
        ),
        orders.filter(pl.col("builder_id").is_not_null(), pl.col("unit").is_not_null()).select(
            pl.col("replay").cast(pl.String),
            pl.col("builder_id").alias("factory"),
            "frame",
            pl.lit(_ORDER).alias("rank"),
            pl.lit("order").alias("kind"),
            pl.lit(None, pl.Int32).alias("team"),
            pl.col("unit").map_elements(type_of, return_dtype=pl.String).alias("unit_type"),
            "count",
        ),
        repeats.explode("targets")
        .filter(pl.col("targets").is_not_null())
        .select(
            pl.col("replay").cast(pl.String),
            pl.col("targets").alias("factory"),
            "frame",
            pl.lit(_ORDER).alias("rank"),
            pl.lit("repeat").alias("kind"),
            pl.lit(None, pl.Int32).alias("team"),
            pl.lit(None, pl.String).alias("unit_type"),
            (pl.col("params").list.first().fill_null(0) > 0).cast(pl.Int32).alias("count"),
        ),
    ]
    # the units the factories made, when they were finished: the first ``finished`` line of
    # the unit id after its ``created`` line names the factory as its builder
    started = (
        events.filter(pl.col("kind") == "created", pl.col("builder").is_not_null())
        .select("replay", "unit_id", pl.col("frame").alias("started"), "builder", "unit_def")
        .sort("started")
    )
    finished = (
        events.filter(pl.col("kind") == "finished")
        .select("replay", "unit_id", pl.col("frame").alias("finished"))
        .sort("finished")
    )
    built = started.join_asof(
        finished,
        left_on="started",
        right_on="finished",
        by=["replay", "unit_id"],
        strategy="forward",
        check_sortedness=False,
    ).filter(pl.col("finished").is_not_null())
    parts.append(
        built.select(
            "replay",
            pl.col("builder").alias("factory"),
            pl.col("finished").alias("frame"),
            pl.lit(_BUILT).alias("rank"),
            pl.lit("built").alias("kind"),
            pl.lit(None, pl.Int32).alias("team"),
            pl.col("unit_def").map_elements(type_of, return_dtype=pl.String).alias("unit_type"),
            pl.lit(1).alias("count"),
        )
    )
    found = pl.concat(
        [
            part.select([pl.col(name).cast(dtype) for name, dtype in schema.items()])
            for part in parts
        ]
    )
    # only the units that are factories: orders and repeats reach other units too
    return (
        found.join(
            life.select("replay", pl.col("unit_id").cast(pl.Int32).alias("factory")).unique(),
            on=["replay", "factory"],
        )
        .with_row_index("_order")
        .sort("replay", "factory", "frame", "rank", "_order")
        .drop("_order")
    )


def factory_amounts(
    played: pl.DataFrame,
    roles: Sequence[str],
    constructors: Iterable[str],
    ally_teams: Mapping[tuple[str, int], int],
) -> pl.DataFrame:
    """The changes `played` (`factory_events`) make to each team's factory columns:
    ``replay``, ``team``, ``frame``, ``column``, ``amount``, for `running_sums`."""
    role_set, constructor_set = frozenset(roles), frozenset(constructors)
    found: list[tuple[str, int, int, str, int]] = []
    factories: dict[tuple[str, int], _Factory] = {}

    for replay, factory_id, frame, _, kind, team, unit_type, count in played.iter_rows():
        key = (replay, factory_id)
        factory = factories.get(key)
        if kind == "created":
            factory = factories[key] = _Factory(team)
            before: Counter[str] = Counter()
            before_team = team
        elif factory is None:
            continue  # an order or a unit of a factory not alive then
        else:
            before = factory.values(role_set, constructor_set)
            before_team = factory.team
        if kind == "finished":
            factory.finished = True
        elif kind == "given":
            if ally_teams.get((replay, before_team)) != ally_teams.get((replay, team)):
                factory.queue.clear()
                factory.repeat = False
            factory.team = team
        elif kind == "destroyed":
            factory.queue.clear()
            factory.finished = False
            del factories[key]
        elif kind == "order":
            if count > 0:
                factory.queue[unit_type] += count
            else:
                factory.queue[unit_type] = max(0, factory.queue[unit_type] + count)
        elif kind == "repeat":
            factory.repeat = count > 0
        elif kind == "built":
            if not factory.repeat and factory.queue[unit_type] > 0:
                factory.queue[unit_type] -= 1
        after = factory.values(role_set, constructor_set) if kind != "destroyed" else Counter()
        if before_team == factory.team:
            for column in before.keys() | after.keys():
                change = after[column] - before[column]
                if change:
                    found.append((replay, factory.team, frame, column, change))
        else:
            found += [(replay, before_team, frame, c, -v) for c, v in before.items() if v]
            found += [(replay, factory.team, frame, c, v) for c, v in after.items() if v]
    return _amounts(found)


def _amounts(found: list[tuple[str, int, int, str, int]]) -> pl.DataFrame:
    return pl.DataFrame(
        found,
        schema={
            "replay": pl.String,
            "team": pl.Int32,
            "frame": pl.Int32,
            "column": pl.String,
            "amount": pl.Float32,
        },
        orient="row",
    )


# --- builders


def unit_def_names(states: pl.DataFrame) -> pl.DataFrame:
    """``replay``, ``unit_def_id``, ``name`` of every unit type of the games' ``game``
    rows (with ``unit_defs``)."""
    return (
        states.select("replay", "unit_defs")
        .explode("unit_defs")
        .unnest("unit_defs")
        .select(pl.col("replay").cast(pl.String), "unit_def_id", "name")
        .filter(pl.col("unit_def_id").is_not_null())
    )


def construction_amounts(
    queues: pl.DataFrame,
    names: pl.DataFrame,
    events: pl.DataFrame,
    roles: Sequence[str],
    ally_teams: Mapping[tuple[str, int], int],
) -> pl.DataFrame:
    """The changes the builders' queues make to each team's ``construction_queued_<type>``
    columns: ``replay``, ``team``, ``frame``, ``column``, ``amount``.

    A structure planned is counted once per team, however many of its builders have it in
    their queues: players give one list to several builders at once, each of which then
    holds all of it. A build order is that structure by its type and place.

    `queues` are rows of the state's ``queues`` tables (by unit and frame), `names` the
    unit types by id (`unit_def_names`) and `events` the ``events`` tables: a builder's
    queue goes with it to an allied team, and is gone when it is destroyed or goes to an
    enemy. A build order has the negative id of the unit type it builds."""
    role_set = frozenset(roles)
    # the command of a build order of each unit type, and the column it counts for
    build_commands = pl.DataFrame(
        [
            (replay, -unit_def_id, _column(CONSTRUCTION_PREFIX, type_of(name), role_set))
            for replay, unit_def_id, name in names.iter_rows()
        ],
        schema={"replay": pl.String, "command": pl.Int32, "build_column": pl.String},
        orient="row",
    )
    rows = queues.with_columns(pl.col("replay").cast(pl.String)).with_row_index("_row")
    # each order as the structure it plans (its column, command and place, "<column>
    # <command> <x> <z>"), null for orders that build nothing
    params = pl.col("orders").struct.field("params")
    orders = (
        rows.select("_row", "replay", "orders")
        .explode("orders")
        .with_row_index("_order")
        .with_columns(pl.col("orders").struct.field("command").cast(pl.Int32).alias("command"))
        .join(build_commands, on=["replay", "command"], how="left")
        .sort("_order")
        .with_columns(
            pl.when(pl.col("command") < 0)
            .then(
                pl.concat_str(
                    pl.col("build_column").fill_null(CONSTRUCTION_PREFIX + OTHER),
                    pl.col("command").cast(pl.String),
                    params.list.get(0, null_on_oob=True).cast(pl.String).fill_null(""),
                    params.list.get(2, null_on_oob=True).cast(pl.String).fill_null(""),
                    separator=" ",
                )
            )
            .alias("column")
        )
        .group_by("_row", maintain_order=True)
        .agg(pl.col("column").filter(pl.col("orders").is_not_null()))
    )
    rows = rows.drop("orders").join(orders, on="_row", how="left")
    # only the builders that ever had a build order: most rows are turrets' repairs
    building = (
        rows.filter(pl.col("column").list.drop_nulls().list.len() > 0)
        .select("replay", "unit_id")
        .unique()
    )
    rows = rows.join(building, on=["replay", "unit_id"])
    life = (
        events.with_columns(pl.col("replay").cast(pl.String), pl.col("kind").cast(pl.String))
        .filter(pl.col("kind").is_in(["given", "destroyed"]))
        .join(building, on=["replay", "unit_id"])
    )
    # in time order across the builders, since a team's count depends on all of them; a
    # builder's own rows in a frame stay in the order the table has them
    steps = pl.concat(
        [
            rows.select(
                "replay",
                pl.col("unit_id").cast(pl.Int32),
                pl.col("frame").cast(pl.Int32),
                pl.lit(1, pl.Int8).alias("rank"),
                pl.col("change").cast(pl.String).alias("kind"),
                pl.col("team").cast(pl.Int32),
                pl.col("dropped").cast(pl.Int32),
                "column",
            ),
            life.select(
                "replay",
                pl.col("unit_id").cast(pl.Int32),
                pl.col("frame").cast(pl.Int32),
                # given before the queue rows of its frame, destroyed after them
                pl.when(pl.col("kind") == "given").then(0).otherwise(2).cast(pl.Int8).alias("rank"),
                "kind",
                pl.col("team").cast(pl.Int32),
                pl.lit(None, pl.Int32).alias("dropped"),
                pl.lit(None, pl.List(pl.String)).alias("column"),
            ),
        ]
    ).sort("replay", "frame", "rank", maintain_order=True)

    found: list[tuple[str, int, int, str, int]] = []
    queues_now: dict[tuple[str, int], list[str | None]] = {}
    teams_now: dict[tuple[str, int], int] = {}
    # per team, how many of its builders have each structure in their queues
    holders: dict[tuple[str, int], Counter[str]] = {}

    def hold(replay: str, team: int, frame: int, structure: str, change: int) -> None:
        held = holders.setdefault((replay, team), Counter())
        was = held[structure]
        held[structure] = was + change
        if (was > 0) != (held[structure] > 0):
            column = structure.split(" ", 1)[0]
            found.append((replay, team, frame, column, 1 if held[structure] > 0 else -1))
        if held[structure] <= 0:
            del held[structure]

    for replay, unit_id, frame, _, kind, team, dropped, columns_of in steps.iter_rows():
        key = (replay, unit_id)
        columns_of = columns_of or []  # an empty queue
        before = queues_now.get(key, [])
        before_team = teams_now.get(key, team)
        after_team = before_team
        if kind == "set":
            after = list(columns_of)
        elif kind == "head":
            after = list(columns_of) + before[1:]
        elif kind == "drop":
            after = before[dropped:] + list(columns_of)
        elif kind == "given":
            allied = ally_teams.get((replay, before_team)) == ally_teams.get((replay, team))
            after = before if allied else []
            after_team = team
        else:  # destroyed
            after = []
        if kind in ("set", "head", "drop") and team is not None and team >= 0:
            after_team = team
        counts_before = Counter(structure for structure in before if structure is not None)
        counts_after = Counter(structure for structure in after if structure is not None)
        if before_team == after_team:
            for structure in counts_before.keys() | counts_after.keys():
                change = counts_after[structure] - counts_before[structure]
                if change:
                    hold(replay, after_team, frame, structure, change)
        else:
            for structure, count in counts_before.items():
                hold(replay, before_team, frame, structure, -count)
            for structure, count in counts_after.items():
                hold(replay, after_team, frame, structure, count)
        if kind == "destroyed":
            queues_now.pop(key, None)
            teams_now.pop(key, None)
        else:
            queues_now[key] = after
            teams_now[key] = after_team
    return _amounts(found)


# --- both


def queued_sums(
    orders: pl.DataFrame,
    commands: pl.DataFrame,
    events: pl.DataFrame,
    queues: pl.DataFrame,
    states: pl.DataFrame,
    types: pl.DataFrame,
    factory: Sequence[str],
    construction: Sequence[str],
) -> pl.DataFrame:
    """The ``queued`` columns of every team of some games after each frame with a change
    (`reason8.context.builders.running_sums`, by ``team``).

    `orders` are the decision table's rows of the games (the factory orders are used),
    `commands` their commands with the units they reached (``targets``), `events` and
    `queues` the state's tables, `states` the state's ``game`` rows (``replay``, ``game``,
    ``teams``, ``unit_defs``), `types` the builder types, and `factory` and
    `construction` the types of the columns (`factory_roles`, `construction_roles`)."""
    ally_teams = _ally_teams(states)
    played = factory_events(
        orders.filter(pl.col("kind") == FACTORY_ORDER),
        commands.filter(pl.col("command") == REPEAT_COMMAND),
        events,
        types,
        states,
    )
    amounts = pl.concat(
        [
            factory_amounts(played, factory, _constructor_types(types), ally_teams),
            construction_amounts(queues, unit_def_names(states), events, construction, ally_teams),
        ]
    )
    return builders.running_sums(amounts, "team", columns(factory, construction))
