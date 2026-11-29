"""Checks that the lines of state format 8 add up, with each other and with the engine.

Format 8 adds damage per unit pair and second, the health of structures, the positions of
engaged units every second, builders' command queues, what each team sent, received and
wasted every second, and the engine's own team statistics (`reason8.headless.tables`).
`check()` compares them, on the tables of one game:

``damage``
    the damage of ``unit_damage`` against the lines format 7 already had: per second and
    pair of enemy teams (``damage``) and each unit's first hit by each enemy team
    (``hits``); against the damage the engine counted for each team (``team_stats``); and
    the share whose attacker is not known
``health``
    the rows are of structures that stood, finished, at that frame; how many builders'
    repair jobs on a structure found it below full health
``positions``
    the rows are of units that can move and stood at that frame, and how fast a unit would
    have moved between a row and its nearest snapshot (a wrong unit or place shows as an
    impossible speed)
``queues``
    the rows by kind of change, and that every unit with a queue is a builder type
``team_stats``
    per team, the units finished, destroyed and given, and the resources sent, received
    and wasted of the resource rows, against the engine's statistics at the same frame

`reason8 headless tables --check` runs it with the other checks.
"""

from __future__ import annotations

import polars as pl

#: Faster than this, in map units per frame, no unit moves: the fastest aircraft fly about
#: 12 (`maxvelocity`); a row and a snapshot farther apart than that are of different units.
MAX_SPEED = 20.0
#: How far apart a positions row and its snapshot may be, in frames, to be compared.
SNAPSHOT_FRAMES = 150


def check(game_tables: dict[str, pl.DataFrame]) -> dict:
    """The checks of the module docstring on the tables of one game; empty before format 8."""
    game = game_tables["game"].row(0, named=True)
    if game["damage_frames"] is None:
        return {}
    tables = {name: frame.drop("replay") for name, frame in game_tables.items()}
    lives = unit_lives(tables["events"])
    return {
        "damage": _damage(game, tables),
        "health": _health(game, tables, lives),
        "positions": _positions(game, tables, lives),
        "queues": _queues(game, tables),
        "army_queues": _army_queues(game, tables, lives),
        "unit_states": _unit_states(tables, lives),
        "targets": _targets(game, tables, lives),
        "coverage": _coverage(game, tables),
        "stockpiles": {"rows": tables["stockpiles"].height},
        "team_stats": _team_stats(tables),
    }


def unit_lives(events: pl.DataFrame) -> pl.DataFrame:
    """One row per life of a unit id: ``unit_id``, ``unit_def``, ``created``, ``finished``
    and ``destroyed`` frames (null: not, by the end). Unit ids are used again."""
    created = (
        events.filter(pl.col("kind") == "created")
        .select("unit_id", pl.col("unit_def").cast(pl.String), pl.col("frame").alias("created"))
        .sort("unit_id", "created")
    )
    created = created.with_columns(
        pl.col("created").shift(-1).over("unit_id").alias("next_created")
    )

    def first_after(kind: str) -> pl.DataFrame:
        return (
            created.join(
                events.filter(pl.col("kind") == kind).select("unit_id", "frame"), on="unit_id"
            )
            .filter(
                (pl.col("frame") >= pl.col("created"))
                & (pl.col("next_created").is_null() | (pl.col("frame") <= pl.col("next_created")))
            )
            .group_by("unit_id", "created")
            .agg(pl.col("frame").min().alias(kind))
        )

    return (
        created.join(first_after("finished"), on=["unit_id", "created"], how="left")
        .join(first_after("destroyed"), on=["unit_id", "created"], how="left")
        .drop("next_created")
    )


def _alive_at(rows: pl.DataFrame, lives: pl.DataFrame) -> pl.DataFrame:
    """`rows` (with ``unit_id`` and ``frame``) with the life of the unit at that frame:
    ``unit_def``, ``finished`` and ``destroyed`` (null ``unit_def``: no unit had the id)."""
    return (
        rows.with_row_index("_row")
        .sort("frame")
        .join_asof(
            lives.sort("created"),
            left_on="frame",
            right_on="created",
            by="unit_id",
            strategy="backward",
            check_sortedness=False,
        )
        .sort("_row")
        .drop("_row")
    )


def _ally_of(game: dict) -> dict[int, int]:
    return {team["team"]: team["ally_team"] for team in game["teams"]}


def _damage(game: dict, tables: dict[str, pl.DataFrame]) -> dict:
    damage = tables["unit_damage"]
    ally = _ally_of(game)
    gaia = {team["team"] for team in game["teams"] if team["gaia"]}
    total = float(damage["damage"].sum() or 0)
    unknown = float(damage.filter(pl.col("attacker") < 0)["damage"].sum() or 0)
    # format 7's lines: damage between enemy teams with a known attacker, paralysis included
    enemies = damage.filter(
        (pl.col("attacker") >= 0)
        & ~pl.col("attacker_team").is_in(list(gaia))
        & (
            pl.col("team").replace_strict(ally, default=-1)
            != pl.col("attacker_team").replace_strict(ally, default=-2)
        )
    )
    per_second = (
        enemies.group_by("frame", "team", pl.col("attacker_team").alias("by_team"))
        .agg((pl.col("damage") + pl.col("paralysis")).sum().alias("pairs"))
        .join(
            tables["damage"].select("frame", "team", "by_team", "damage"),
            on=["frame", "team", "by_team"],
            how="full",
            coalesce=True,
        )
        .fill_null(0)
    )
    # the line of format 7 rounds each second's sum to a whole number
    differing = per_second.filter((pl.col("pairs") - pl.col("damage")).abs() > 1)
    hits = tables["hits"].select("frame", "unit_id", pl.col("by").alias("attacker"))
    first_hits_found = (
        hits.join(
            damage.select(pl.col("frame").alias("second"), "unit_id", "attacker"),
            on=["unit_id", "attacker"],
        )
        .filter(
            (pl.col("second") >= pl.col("frame"))
            & (pl.col("second") < pl.col("frame") + game["damage_frames"])
        )
        .unique(["frame", "unit_id", "attacker"])
        .height
    )
    return {
        "rows": damage.height,
        "damage": round(total),
        "paralysis": round(float(damage["paralysis"].sum() or 0)),
        "attacker_unknown_share": round(unknown / total, 4) if total else None,
        "seconds_of_enemy_teams": per_second.height,
        "seconds_differing_from_damage_lines": differing.height,
        "enemy_damage": round(float(per_second["pairs"].sum() or 0)),
        "damage_lines": round(float(per_second["damage"].sum() or 0)),
        "first_hits": hits.height,
        "first_hits_found": first_hits_found,
        "engine": _damage_against_engine(damage, tables["team_stats"]),
    }


def _damage_against_engine(damage: pl.DataFrame, team_stats: pl.DataFrame) -> dict:
    """Per team, the damage received and dealt of ``unit_damage`` up to the last statistics
    frame against the engine's own count then."""
    if team_stats.height == 0:
        return {}
    last = team_stats.group_by("team").agg(pl.all().sort_by("frame").last())
    rows = []
    for stats in last.iter_rows(named=True):
        until = damage.filter(pl.col("frame") <= stats["frame"])
        received = until.filter(pl.col("team") == stats["team"])
        dealt = until.filter(pl.col("attacker_team") == stats["team"])
        rows.append(
            {
                "team": stats["team"],
                "received": float(received["damage"].sum() or 0),
                "received_engine": stats["damage_received"],
                "dealt": float(dealt["damage"].sum() or 0),
                "dealt_engine": stats["damage_dealt"],
            }
        )
    frame = pl.DataFrame(rows)
    return {
        "received": round(float(frame["received"].sum())),
        "received_engine": round(float(frame["received_engine"].sum())),
        "dealt": round(float(frame["dealt"].sum())),
        "dealt_engine": round(float(frame["dealt_engine"].sum())),
    }


def _static_types(game: dict) -> set[str]:
    return {unit_def["name"] for unit_def in game["unit_defs"] if unit_def["static"]}


def _health(game: dict, tables: dict[str, pl.DataFrame], lives: pl.DataFrame) -> dict:
    health = _alive_at(tables["health"], lives)
    static = _static_types(game)
    standing = (
        pl.col("finished").is_not_null()
        & (pl.col("finished") <= pl.col("frame"))
        & (pl.col("destroyed").is_null() | (pl.col("destroyed") >= pl.col("frame")))
    )
    # repair jobs on a finished structure: its health then, from the last row before
    repairs = _alive_at(
        tables["work"]
        .filter((pl.col("task") == "repair") & pl.col("target_unit").is_not_null())
        .select("frame", pl.col("target_unit").alias("unit_id")),
        lives,
    ).filter(pl.col("unit_def").is_in(list(static)) & standing)
    known = (
        repairs.sort("frame")
        .join_asof(
            tables["health"].sort("frame").rename({"frame": "health_frame"}),
            left_on="frame",
            right_on="health_frame",
            by="unit_id",
            strategy="backward",
            check_sortedness=False,
        )
        .with_columns(
            pl.when(pl.col("health_frame") >= pl.col("created"))
            .then(pl.col("health_pct"))
            .otherwise(100)
            .alias("health_pct")
        )
    )
    return {
        "rows": health.height,
        "units": health["unit_id"].n_unique(),
        "not_a_structure": health.filter(~pl.col("unit_def").is_in(list(static))).height,
        "not_standing": health.filter(~standing).height,
        "repair_jobs_on_structures": known.height,
        "repair_jobs_below_full": known.filter(pl.col("health_pct") < 100).height,
    }


def _positions(game: dict, tables: dict[str, pl.DataFrame], lives: pl.DataFrame) -> dict:
    positions = _alive_at(tables["positions"], lives)
    static = _static_types(game)
    standing = (
        pl.col("finished").is_not_null()
        & (pl.col("finished") <= pl.col("frame"))
        & (pl.col("destroyed").is_null() | (pl.col("destroyed") >= pl.col("frame")))
    )
    snapshots = tables["units"].select(
        "unit_id",
        pl.col("frame").alias("snapshot_frame"),
        pl.col("x").alias("sx"),
        pl.col("z").alias("sz"),
    )
    nearest = (
        tables["positions"]
        .sort("frame")
        .join_asof(
            snapshots.sort("snapshot_frame"),
            left_on="frame",
            right_on="snapshot_frame",
            by="unit_id",
            strategy="nearest",
            check_sortedness=False,
        )
        .filter((pl.col("snapshot_frame") - pl.col("frame")).abs() <= SNAPSHOT_FRAMES)
        .with_columns(
            (
                ((pl.col("x") - pl.col("sx")) ** 2 + (pl.col("z") - pl.col("sz")) ** 2).sqrt()
                / (pl.col("snapshot_frame") - pl.col("frame")).abs()
            ).alias("speed")
        )
    )
    seconds = tables["positions"]["frame"].n_unique()
    return {
        "rows": positions.height,
        "units": positions["unit_id"].n_unique(),
        "units_per_second": round(positions.height / seconds, 1) if seconds else 0,
        "not_mobile": positions.filter(pl.col("unit_def").is_in(list(static))).height,
        "not_standing": positions.filter(~standing).height,
        "compared_with_a_snapshot": nearest.height,
        "faster_than_possible": nearest.filter(pl.col("speed") > MAX_SPEED).height,
    }


def _queues(game: dict, tables: dict[str, pl.DataFrame]) -> dict:
    queues = tables["queues"]
    builders = _alive_at(queues.select("frame", "unit_id"), unit_lives(tables["events"]))
    builder_types = set(game["builder_types"] or [])
    return {
        "rows": queues.height,
        "builders": queues["unit_id"].n_unique(),
        "by_change": dict(queues.group_by("change").len().sort("change").iter_rows()),
        "orders_written": int(queues["orders"].list.len().sum() or 0),
        "not_a_builder_type": builders.filter(~pl.col("unit_def").is_in(list(builder_types)))
        .select("unit_id")
        .n_unique(),
    }


_STANDING = (
    pl.col("finished").is_not_null()
    & (pl.col("finished") <= pl.col("frame"))
    & (pl.col("destroyed").is_null() | (pl.col("destroyed") >= pl.col("frame")))
)


def _army_queues(game: dict, tables: dict[str, pl.DataFrame], lives: pl.DataFrame) -> dict:
    queues = tables["army_queues"]
    units = _alive_at(queues.select("frame", "unit_id"), lives)
    not_army = set(game["builder_types"] or []) | _static_types(game)
    return {
        "rows": queues.height,
        "units": queues["unit_id"].n_unique(),
        "by_change": dict(queues.group_by("change").len().sort("change").iter_rows()),
        "not_an_army_unit": units.filter(pl.col("unit_def").is_in(list(not_army))).height,
        "not_standing": units.filter(~_STANDING).height,
    }


def _unit_states(tables: dict[str, pl.DataFrame], lives: pl.DataFrame) -> dict:
    states = tables["unit_states"]
    carried = _alive_at(
        states.filter(pl.col("transporter").is_not_null()).select(
            "frame", pl.col("transporter").alias("unit_id")
        ),
        lives,
    )
    return {
        "rows": states.height,
        "not_standing": _alive_at(states.select("frame", "unit_id"), lives)
        .filter(~_STANDING)
        .height,
        "stunned_rows": states.filter(pl.col("stunned")).height,
        "cloaked_rows": states.filter(pl.col("cloaked")).height,
        "carried_rows": carried.height,
        "transporter_not_standing": carried.filter(~_STANDING).height,
    }


def _targets(game: dict, tables: dict[str, pl.DataFrame], lives: pl.DataFrame) -> dict:
    """Rows of ``targets``, and of those aiming at a unit, how many aim at one that stood
    then, and at an enemy's."""
    targets = tables["targets"]
    at_units = targets.filter(pl.col("target_unit").is_not_null())
    ally = _ally_of(game)
    owners = _owners(tables["events"])
    aimed = _alive_at(at_units.select("frame", pl.col("target_unit").alias("unit_id")), lives)
    shooters = at_units.select("frame", "unit_id").with_row_index("_row")
    pairs = (
        shooters.join(_owner_at(shooters, owners), on="_row", how="left")
        .rename({"team": "shooter_team"})
        .hstack(
            _owner_at(
                at_units.select("frame", pl.col("target_unit").alias("unit_id")).with_row_index(
                    "_row"
                ),
                owners,
            ).select(pl.col("team").alias("target_team"))
        )
    )
    enemy = pairs.filter(
        pl.col("shooter_team").replace_strict(ally, default=-1)
        != pl.col("target_team").replace_strict(ally, default=-2)
    )
    return {
        "rows": targets.height,
        "aiming_at_units": at_units.height,
        "target_not_standing": aimed.filter(~_STANDING).height,
        "target_an_enemy": enemy.height,
    }


def _owners(events: pl.DataFrame) -> pl.DataFrame:
    """Each unit id's team from each of its created and given lines on."""
    return (
        events.filter(pl.col("kind").is_in(["created", "given"]))
        .select("unit_id", pl.col("frame").alias("since"), "team")
        .sort("since")
    )


def _owner_at(rows: pl.DataFrame, owners: pl.DataFrame) -> pl.DataFrame:
    """`rows` (``_row``, ``unit_id``, ``frame``) with ``team``: the unit's team then."""
    return (
        rows.sort("frame")
        .join_asof(
            owners,
            left_on="frame",
            right_on="since",
            by="unit_id",
            strategy="backward",
            check_sortedness=False,
        )
        .sort("_row")
        .select("_row", "team")
    )


def _coverage(game: dict, tables: dict[str, pl.DataFrame]) -> dict:
    """Whether the grid's sight agrees with the sight events: the enemy units an ally team
    has in sight at a coverage frame (by its sight lines), where the snapshot of that frame
    puts them, lie in a square of the grid it has in sight, or next to one. The grid is
    sampled at the middle of each square, so a unit at the edge of sight can lie in a square
    whose middle is out of it; aircraft are seen farther than units on the ground."""
    coverage = tables["coverage"]
    if coverage.height == 0:
        return {"rows": 0}
    sight = (
        tables["visibility"]
        .filter(pl.col("sense") == "los")
        .select("unit_id", "ally_team", pl.col("frame").alias("since"), "entered")
        .sort("since")
    )
    grid_frames = coverage.select("frame", "ally_team").unique()
    seen = (
        tables["units"]
        .select("frame", "unit_id", "x", "z")
        .join(grid_frames, on="frame")
        .sort("frame")
        .join_asof(
            sight,
            left_on="frame",
            right_on="since",
            by=["unit_id", "ally_team"],
            strategy="backward",
            check_sortedness=False,
        )
        .filter(pl.col("entered").fill_null(False))
    )
    grids = {(row["frame"], row["ally_team"]): row for row in coverage.iter_rows(named=True)}

    def in_sight(grid: dict, column: int, row: int) -> bool:
        index = row * grid["columns"] + column
        if column < 0 or row < 0 or column >= grid["columns"] or index // 4 >= len(grid["los"]):
            return False
        return bool((int(grid["los"][index // 4], 16) >> (3 - index % 4)) & 1)

    inside = near = 0
    for frame, ally_team, x, z in seen.select("frame", "ally_team", "x", "z").iter_rows():
        grid = grids[(frame, ally_team)]
        column, row = int(x // grid["cell"]), int(z // grid["cell"])
        inside += in_sight(grid, column, row)
        near += any(in_sight(grid, column + dx, row + dz) for dx in (-1, 0, 1) for dz in (-1, 0, 1))
    return {
        "rows": coverage.height,
        "units_in_sight": seen.height,
        "in_a_square_in_sight": inside,
        "next_to_a_square_in_sight": near,
    }


def _team_stats(tables: dict[str, pl.DataFrame]) -> dict:
    """Per team, at the frame of its last statistics row: the engine's count against the
    events and resource rows up to that frame. Returns the largest differences."""
    team_stats = tables["team_stats"]
    if team_stats.height == 0:
        return {}
    events = tables["events"]
    resources = tables["resources"]
    last = team_stats.group_by("team").agg(pl.all().sort_by("frame").last())
    differences: dict[str, list] = {}
    for stats in last.sort("team").iter_rows(named=True):
        until = pl.col("frame") <= stats["frame"]
        of_team = events.filter(until & (pl.col("team") == stats["team"]))
        flows = resources.filter(until & (pl.col("team") == stats["team"]))
        ours = {
            "units_produced": of_team.filter(pl.col("kind") == "finished").height,
            "units_died": of_team.filter(pl.col("kind") == "destroyed").height,
            "units_received": of_team.filter(pl.col("kind") == "given").height,
            **{
                field: float(flows[field].sum() or 0)
                for field in (
                    "metal_sent",
                    "metal_received",
                    "metal_excess",
                    "energy_sent",
                    "energy_received",
                    "energy_excess",
                )
            },
        }
        for field, value in ours.items():
            differences.setdefault(field, []).append(
                (round(value - stats[field], 1), stats["team"], round(stats[field], 1))
            )
    return {
        field: {
            "largest_difference": max(rows, key=lambda row: abs(row[0]))[0],
            "team": max(rows, key=lambda row: abs(row[0]))[1],
            "engine_total": round(sum(row[2] for row in rows), 1),
        }
        for field, rows in differences.items()
    }
