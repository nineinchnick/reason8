"""The general's existing inputs immediately before reviewed decisions."""

from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl
import torch

from reason8 import paths
from reason8.analysis.unit_classes import ARMY, SCOUT
from reason8.army import general
from reason8.army import general_data as data
from reason8.context import views_sql
from reason8.context.army_loader import CLASS_INDEX
from reason8.context.army_views_sql import set_numbering
from reason8.headless.tables import expand_queues
from tools.army_general_data import Sources, team_pings

HERE = Path(__file__).parent


@dataclass(frozen=True, kw_only=True)
class Observation:
    grid: torch.Tensor
    units: dict[str, dict]
    columns: int
    rows: int
    flips: int

    def cell(self, x, z):
        cx = min(max(int(x // general.CELL), 0), self.columns - 1)
        cz = min(max(int(z // general.CELL), 0), self.rows - 1)
        if self.flips & 1:
            cx = self.columns - 1 - cx
        if self.flips & 2:
            cz = self.rows - 1 - cz
        return cz * general.SIDE + cx

    def center(self, cell):
        z, x = divmod(cell, general.SIDE)
        if self.flips & 1:
            x = self.columns - 1 - x
        if self.flips & 2:
            z = self.rows - 1 - z
        return ((x + 0.5) * general.CELL, (z + 0.5) * general.CELL)


def observations(split: str, decisions: list[dict]):
    if not decisions:
        raise ValueError("No reviewed decision frames")
    with TemporaryDirectory() as work:
        root = Path(work)
        sources = Sources(
            split,
            clean=paths.data_dir() / "datasets/clean_games",
            out=paths.data_dir() / "scratch" / "raid-general",
        )
        sources.work = root / "work"
        spots = pl.read_parquet(sources.policy / "metal_spots.parquet")
        matches = sorted({row["match"] for row in decisions})
        for game in sources.chosen(matches, None):
            match = game["match_id"]
            chosen = [(row["team"], row["frame"]) for row in decisions if row["match"] == match]
            if any(not 0 < frame <= game["until_frame"] for _, frame in chosen):
                raise ValueError(f"Decision outside match {match}")
            times = pl.DataFrame(
                sorted(set(chosen)), schema={"team": pl.Int16, "frame": pl.Int32}, orient="row"
            )
            sources.prepare(game)
            units = _extract(sources, game, times, root / str(match))
            packed = general.pack(root, [match], spots, placed_classes=len(general.PLACED_CLASSES))
            reader = general.OnDevice(packed, torch.device("cpu"))
            for index, row in enumerate(packed.moments.iter_rows(named=True)):
                key = (row["team"], row["frame"])
                yield (
                    (match, key[0], key[1] + 1),
                    Observation(
                        grid=reader.inputs(torch.tensor([index]))[0],
                        units={unit["key"]: unit for unit in units.get(key, [])},
                        columns=row["columns"],
                        rows=row["rows"],
                        flips=row["flips"],
                    ),
                )


def _extract(sources, game, times, directory):
    replay = game["replay"]
    end = times["frame"].max() - 1
    teams = pl.read_parquet(sources.folder / "teams.parquet")
    if set(times["team"]) - set(teams["team"]):
        raise ValueError(f"Unknown team for {replay}")
    variables = {
        **sources.variables(),
        **data.SETTINGS,
        **data.KNOWLEDGE_SETTINGS,
        **data.ANSWER_SETTINGS,
        "game": game["match_id"],
        "map_name": game["map"],
        "end_frame": end,
        "last_frame": end,
        "game_end_frame": game["until_frame"],
        "columns": teams["map_x"].max() // general.CELL,
        "rows": teams["map_z"].max() // general.CELL,
        "step_frames": data.STEP_FRAMES,
        "horizons": [0],
        "army_classes": [name for name in ARMY if name != SCOUT] + [data.FIGHTER],
        "moment_kinds": list(data.MOMENT_KINDS),
    }
    directory.mkdir()
    with views_sql.connect(threads=2, memory_limit="6GB") as db:
        classes = [
            CLASS_INDEX.get("air" if c == data.FIGHTER else c, CLASS_INDEX["other"])
            for c in sources.kinds["class"]
        ]
        set_numbering(db, sources.kinds["unit_def"].to_list(), classes)
        views_sql.table_of(db, "opportunities", times)
        views_sql.table_of(db, "kinds", sources.kinds)
        views_sql.table_of(db, "pings", team_pings(sources, replay))
        for name, value in variables.items():
            db.execute(f"set variable {name} = ?", [value])
        data.load_sight_entries(db, pl.read_parquet(sources.state_file(replay, "visibility")))
        files = list(data.FILES)
        files[files.index("05_moments.sql")] = HERE / "decisions.sql"
        files.insert(files.index("04_events.sql"), HERE / "evidence.sql")
        data.run_files(db, files)
        queues = pl.read_parquet(sources.state_file(replay, "army_queues")).filter(
            pl.col("frame") <= end
        )
        active = expand_queues(queues.sort("unit_id", "frame", maintain_order=True))
        views_sql.table_of(
            db,
            "active_orders",
            active.select(
                "team",
                "unit_id",
                "frame",
                pl.col("queue").list.len().alias("depth"),
                pl.col("queue").list.first().struct.field("command").alias("command"),
            ).unique(["team", "unit_id", "frame"], keep="last"),
        )
        data.load_knowledge(
            db,
            variables,
            game["match_id"],
            end,
            army_queues=queues,
            resources=pl.read_parquet(sources.state_file(replay, "resources")),
            submerged=sources.submerged(),
        )
        data.run_files(db, (*data.KNOWLEDGE_FILES, HERE / "candidates.sql"))
        for name, table in {
            "moments": "decision_inputs",
            "cells": "moment_cells",
            "knowledge": "knowledge_cells",
            "targets": "moment_targets",
            "starts": "starts",
            "enemy_starts": "enemy_starts",
            "globals": "knowledge_globals",
        }.items():
            db.table(table).write_parquet(str(directory / f"{name}.parquet"))
        return (
            db.sql("from candidates order by team,frame,key")
            .pl()
            .rows_by_key(["team", "frame"], named=True)
        )
