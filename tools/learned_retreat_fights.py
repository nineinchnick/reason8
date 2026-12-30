"""Compare worker warnings on complete fights with the 80% health proxy."""

from pathlib import Path

import duckdb
import polars as pl

from reason8.army.retreat_trees import INPUTS, WORKER_MODELS, risks

SQL = Path(__file__).parent / "sql" / "learned_retreat" / "04_fights.sql"


def evaluate(document: dict, rows: pl.DataFrame, *, risk_frames: int) -> tuple[dict, list]:
    name = document["name"]
    roles = {role for role, model in WORKER_MODELS.items() if model == name}
    if not roles or not set(rows["class"]) <= roles:
        raise ValueError(f"Wrong retreat model for worker fights: {name}")
    scored = rows.with_columns(prediction=risks(document, rows.select(INPUTS).to_numpy()))
    with duckdb.connect(config={"threads": 2, "memory_limit": "1GB"}) as connection:
        connection.register("scored", scored.to_arrow())
        connection.register("cuts", pl.DataFrame({"cut": [i / 20 for i in range(20)]}).to_arrow())
        connection.execute("set variable risk_frames = ?", [risk_frames])
        results = connection.sql(SQL.read_text()).pl()
    cuts = {}
    report = []
    for (role,), part in results.partition_by("class", as_dict=True).items():
        validation = part.filter((pl.col("split") == "validation") & pl.col("map").is_null())
        if validation.is_empty():
            raise ValueError(f"No complete validation fights for {role}")
        baseline = validation.filter(pl.col("cut") == 0).row(0, named=True)
        candidates = validation.filter(
            (pl.col("cut") > 0) & (pl.col("caught") >= max(1, baseline["caught"]))
        )
        # The largest qualifying cut minimizes withdrawals at the required coverage.
        cut = candidates["cut"].max() or 0.05
        if (
            role != "air"
            and 0 < baseline["fatal"] < baseline["fights"]
            and not candidates.is_empty()
            and candidates["false_alarms"].min() <= baseline["false_alarms"]
        ):
            cuts[role] = cut
        for row in part.filter(pl.col("cut").is_in([0.0, cut])).to_dicts():
            row["model"] = name if row["cut"] else "health"
            row["cut"] = row["cut"] or 80
            report.append(row)
    return cuts, report
