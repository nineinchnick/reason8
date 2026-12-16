"""Optional planes appended to the general's original input grid."""

from pathlib import Path

import numpy as np
import polars as pl
import torch

from reason8.army import general
from reason8.army.general_data import SQL
from reason8.context import global_awareness, views_sql

COVERAGE = ("recent_sight_share", "sight_age", "never_seen")
CONTACTS = (
    "enemy_commander",
    "known_enemy_defences",
    "known_enemy_factories",
    "known_enemy_structures",
    "known_structure_age",
)
FAMILIES = {"coverage": COVERAGE, "contacts": CONTACTS, "both": COVERAGE + CONTACTS}


def visible_kinds(kinds: pl.DataFrame, content: Path, version: str) -> pl.DataFrame:
    # Preserve the replay name as the join key, but use the disguise's class and cost.
    disguises = global_awareness.enemy_disguises(content, version)
    # Some historic disguises are absent from the army vocabulary. Treat them
    # like other unknown contacts instead of exposing the real unit.
    names = kinds.select("unit_def", apparent=pl.col("unit_def").cast(pl.String).replace(disguises))
    return names.join(
        kinds.with_columns(unit_def=pl.col("unit_def").cast(pl.String)),
        left_on="apparent",
        right_on="unit_def",
        maintain_order="left",
    ).drop("apparent")


def build(connection, moments: pl.DataFrame) -> np.ndarray:
    decisions = moments.select("team", "frame").with_row_index("moment")
    views_sql.table_of(connection, "decisions", decisions)
    for name in ("rows", "columns"):
        connection.execute(f"set variable {name} = ?", [int(moments[name][0])])
    connection.execute((SQL / "memory.sql").read_text())
    rows = pl.from_arrow(connection.sql("select * from memory_cells").to_arrow_table())
    if len(rows) != len(moments) * int(moments["columns"][0]) * int(moments["rows"][0]):
        raise ValueError("Missing or repeated coverage cells for general decisions")
    moment = rows["moment"].to_numpy()
    flips = moments["flips"].to_numpy()[moment]
    x = rows["cx"].to_numpy()
    z = rows["cz"].to_numpy()
    x = np.where(flips & 1, int(moments["columns"][0]) - 1 - x, x)
    z = np.where(flips & 2, int(moments["rows"][0]) - 1 - z, z)
    result = np.zeros((len(moments), len(COVERAGE + CONTACTS), general.CELLS), np.float16)
    for index, name in enumerate(COVERAGE + CONTACTS):
        result[moment, index, z * general.SIDE + x] = rows[name].fill_null(0).to_numpy()
    return result


def load(directory: Path | None, moments: pl.DataFrame, family: str | None) -> torch.Tensor | None:
    if directory is None and family is None:
        return None
    if directory is None or family is None:
        raise ValueError("The memory directory and input family must be supplied together")
    names = FAMILIES[family]
    first = (COVERAGE + CONTACTS).index(names[0])
    result = np.empty((len(moments), len(names), general.CELLS), np.float16)
    for (match,), game in moments.with_row_index().partition_by("match_id", as_dict=True).items():
        with np.load(directory / f"{match}.npz") as saved:
            np.testing.assert_array_equal(saved["keys"], game.select("team", "frame").to_numpy())
            result[game["index"].to_numpy()] = saved["planes"][:, first : first + len(names)]
    return torch.from_numpy(result)
