"""Read the policy table for training: the orders of a split with the entities before each.

    from reason8.context.policy_loader import PolicyDataset
    dataset = PolicyDataset("data/datasets/policy_v2", "validation")
    for match_id in dataset.match_ids:
        rows = dataset.decisions(match_id)          # the orders of the game (Polars)
        game = dataset.game(match_id)               # its entities (GameEntities)
        views = [game.at(frame, team) for frame, team in
                 rows.select("state_frame", "player_slot").iter_rows()]

A split's rows are read once, its timelines a game at a time (the files are sorted by
game, so a filter on ``match_id`` reads few row groups). docs/reference/context-dataset.md
describes the files.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path

import polars as pl

from reason8.context.entities import GameEntities, read_timelines


class PolicyDataset:
    """One split of the policy table (`reason8.context.policy`)."""

    def __init__(self, directory: str | Path, split: str, columns: Sequence[str] | None = None):
        self.directory = Path(directory)
        self.split = split
        self.rows = pl.read_parquet(self.directory / f"{split}.parquet", columns=columns)
        self.match_ids = sorted(self.rows["match_id"].unique().to_list())
        games = pl.read_parquet(self.directory / "games.parquet")
        self.maps = dict(zip(games["match_id"].to_list(), games["map"].to_list(), strict=True))
        teams = pl.read_parquet(self.directory / "teams.parquet")
        self.teams: dict[int, dict[int, int]] = {}
        for match_id, team, ally_team in teams.select("match_id", "team", "ally_team").iter_rows():
            self.teams.setdefault(match_id, {})[team] = ally_team
        self.spots = pl.read_parquet(self.directory / "metal_spots.parquet")
        types = pl.read_parquet(self.directory / "unit_types.parquet").sort("type")
        self.vocabulary = types["unit_def"].to_list()
        self.extractors = types.filter("extractor")["unit_def"].to_list()
        self.game = lru_cache(maxsize=4)(self._game)

    def decisions(self, match_id: int) -> pl.DataFrame:
        """The rows of one game, by player, decision and builder."""
        return self.rows.filter(pl.col("match_id") == match_id)

    def timelines(self, match_id: int) -> dict[str, pl.DataFrame]:
        """The entity timelines of one game."""
        return read_timelines(self.directory, self.split, match_id)

    def _game(self, match_id: int) -> GameEntities:
        return GameEntities(
            self.timelines(match_id),
            self.teams[match_id],
            self.spots.filter(pl.col("map") == self.maps[match_id]),
            self.vocabulary,
            self.extractors,
        )
