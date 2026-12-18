"""What the engine's weapon numbers are, for following a death back to how it began.

The scoring follows a death without a named destroyer back along the deaths that caused it
(``sql/01_death_chains.sql``): a death explosion to the unit that exploded, a shot that
landed after its shooter died to the shooter. The state export writes only the weapon's
number, which the engine gives by the weapon's place in the game version's sorted list of
weapon names, so a number means another weapon in another version. The game itself writes
what each number is: `tools/own_games_weapons.py` loads it once per game version with the
widget ``reason8_weapon_names.lua``, and `read_weapons` reads the table it writes, with
each weapon's name and the radius its explosion damages, and the unit types that die with
it, destroy themselves with it or fire it.

`weapon_roles` guesses the same from the games scored, without the table
(``sql/weapon_roles.sql``): a unit's own weapon names its shooter in almost every kill, a
death explosion never does, and the units that die just before its victims, next to them,
are the ones that exploded. It is kept only to check it against the table on saved games
(`role_agreement`), which shows what the guess got wrong.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import duckdb
import polars as pl

from reason8.context import views_sql
from reason8.game.unitdefs import UnitDef

SQL = Path(__file__).parent / "sql" / "weapon_roles.sql"
#: The weapon tables of each game version, under the game data folder (``data/bar``).
WEAPON_TABLES = "weapon-tables"
NAMES_FILE = "reason8_weapon_names.tsv"
UNIT_WEAPONS_FILE = "reason8_unit_weapons.tsv"
#: What a unit type does with a weapon: dies with it, destroys itself with it, fires it.
EXPLOSION, SELF_DESTRUCT, SHOT = "explosion", "self_destruct", "shot"
OWNER_SCHEMA = {
    "weapon_def": pl.Int64,
    "name": pl.String,
    "unit_def": pl.String,
    "role": pl.String,
    "reach": pl.Float64,  # the radius its explosion damages
}
RUN_EVENT_SCHEMA = {
    "game": pl.String,
    "event_order": pl.Int64,
    "frame": pl.Int64,
    "kind": pl.String,
    "unit_id": pl.Int64,
    "unit_def": pl.String,
    "team": pl.Int32,
    "attacker": pl.Int64,
    "weapon_def": pl.Int64,
    "x": pl.Float64,
    "z": pl.Float64,
}


@dataclass(frozen=True, kw_only=True)
class Weapons:
    """What the chain step knows of the game version."""

    owners: pl.DataFrame  # `OWNER_SCHEMA`: each weapon number with each unit type's role
    bombs: pl.DataFrame  # unit_def of each crawling bomb (`crawling_bombs`)


def weapon_folder(game_data: Path, game: str) -> Path:
    """Where the weapon table of `game` is kept, under the game data folder."""
    return game_data / WEAPON_TABLES / game


def read_weapons(game_data: Path, game: str, unit_defs: dict[str, UnitDef]) -> Weapons:
    """The weapon table of `game` (`tools/own_games_weapons.py` writes it), with the
    crawling bombs of `unit_defs`."""
    folder = weapon_folder(game_data, game)
    missing = [name for name in (NAMES_FILE, UNIT_WEAPONS_FILE) if not (folder / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"no weapon table of {game} in {folder} ({', '.join(missing)}): "
            f"run tools/own_games_weapons.py {game!r}"
        )
    names = pl.read_csv(folder / NAMES_FILE, separator="\t", quote_char=None)
    unit_weapons = pl.read_csv(folder / UNIT_WEAPONS_FILE, separator="\t", quote_char=None)
    return Weapons(
        owners=weapon_owners(names, unit_weapons),
        bombs=pl.DataFrame({"unit_def": crawling_bombs(unit_defs)}, schema={"unit_def": pl.String}),
    )


def weapon_owners(names: pl.DataFrame, unit_weapons: pl.DataFrame) -> pl.DataFrame:
    """`OWNER_SCHEMA` of the widget's two tables: `names` (weapon_def, name,
    area_of_effect) and `unit_weapons` (unit_def, role, weapon). A weapon no unit type
    lists but whose name begins with a type's name and an underscore is a shot of that
    type: the game names each weapon of a unit's own file so, and some it fires only
    through its scripts (the parts of a rocket that splits)."""
    numbered = names.select(
        pl.col("weapon_def").cast(pl.Int64),
        pl.col("name").str.to_lowercase(),
        pl.col("area_of_effect").cast(pl.Float64).alias("reach"),
    )
    listed = unit_weapons.select(
        pl.col("unit_def"), pl.col("role"), pl.col("weapon").str.to_lowercase().alias("name")
    ).join(numbered, on="name")
    types = sorted(set(unit_weapons["unit_def"]), key=len, reverse=True)
    unlisted = numbered.join(listed.select("name").unique(), on="name", how="anti")
    prefixed = [
        (row["weapon_def"], row["name"], owner, SHOT, row["reach"])
        for row in unlisted.iter_rows(named=True)
        if (owner := next((t for t in types if row["name"].startswith(f"{t}_")), None))
    ]
    return (
        pl.concat(
            [
                listed.select(list(OWNER_SCHEMA)),
                pl.DataFrame(prefixed, schema=OWNER_SCHEMA, orient="row"),
            ]
        )
        .unique()
        .sort("weapon_def", "unit_def", "role")
        .cast(OWNER_SCHEMA)
    )


def crawling_bombs(unit_defs: dict[str, UnitDef]) -> list[str]:
    """The mobile units the game groups as explosives (``unitgroup = "explo"``): the
    crawling bombs, which their owner detonates. Mines are the static ones."""
    return sorted(
        name
        for name, unit in unit_defs.items()
        if unit.custom.get("unitgroup") == "explo" and not unit.is_static
    )


@dataclass(frozen=True, kw_only=True)
class WeaponRoles:
    """What `weapon_roles` guesses of the game version: ``weapon_roles`` and
    ``weapon_family`` of ``sql/weapon_roles.sql``."""

    roles: pl.DataFrame  # weapon_def, role (explosion or shot), owner_def, name, reach
    family: pl.DataFrame  # weapon_def, unit_def


def weapon_roles(
    connection: duckdb.DuckDBPyConnection, run_events: pl.DataFrame, weapons: Weapons
) -> WeaponRoles:
    """The weapon numbers of the games of `run_events` (`RUN_EVENT_SCHEMA`: their life
    events, each game's in the order written) as guessed from them, given only the names
    and the reach of `weapons`' explosions, not their numbers. `connection` holds
    `outcomes.settings` as variables."""
    exploding = weapons.owners.filter(pl.col("role") != SHOT)
    views_sql.table_of(connection, "run_events", run_events.cast(RUN_EVENT_SCHEMA))
    views_sql.table_of(connection, "unit_explosions", exploding.select("unit_def", "name").unique())
    # the guess was made for the game files' ``areaofeffect``, twice the radius
    views_sql.table_of(
        connection,
        "explosion_reach",
        exploding.select("name", (2 * pl.col("reach")).alias("reach")).unique(),
    )
    try:
        connection.execute(SQL.read_text())
    except duckdb.Error as error:
        raise RuntimeError(f"{SQL.name}: {error}") from error
    return WeaponRoles(
        roles=connection.sql("select * from weapon_roles order by weapon_def").pl(),
        family=connection.sql("select * from weapon_family order by weapon_def, unit_def").pl(),
    )


def role_agreement(guessed: WeaponRoles, weapons: Weapons) -> pl.DataFrame:
    """Each weapon number `weapon_roles` guessed beside the table: weapon_def, the guessed
    role and family, the table's (explosion when a type dies or destroys itself with it,
    shot when one fires it, null when the table has neither) and whether the two have the
    same role and the same unit types."""
    exact = weapons.owners.with_columns(
        pl.when(pl.col("role") == SHOT)
        .then(pl.lit(SHOT))
        .otherwise(pl.lit(EXPLOSION))
        .alias("kind")
    )
    exact_kind = exact.group_by("weapon_def").agg(
        pl.col("kind").min().alias("exact_role"),
        pl.col("unit_def").unique().sort().alias("exact_family"),
    )
    guessed_family = guessed.family.group_by("weapon_def").agg(
        pl.col("unit_def").unique().sort().alias("guessed_family")
    )
    return (
        guessed.roles.select("weapon_def", pl.col("role").alias("guessed_role"))
        .join(guessed_family, on="weapon_def", how="left")
        .join(exact_kind, on="weapon_def", how="left")
        .with_columns(
            (pl.col("guessed_role") == pl.col("exact_role")).fill_null(False).alias("same_role"),
            (pl.col("guessed_family") == pl.col("exact_family"))
            .fill_null(False)
            .alias("same_family"),
        )
        .sort("weapon_def")
    )
