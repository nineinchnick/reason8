"""Read the policy table for training: the orders of a split with the entities before each.

    from reason8.context.policy_loader import PolicyDataset
    dataset = PolicyDataset("data/datasets/policy_v1", "validation")
    for match_id in dataset.match_ids:
        rows = dataset.decisions(match_id)          # the orders of the game (Polars)
        game = dataset.game(match_id)               # its entities (GameEntities)
        views = [game.at(frame, team) for frame, team in
                 rows.select("state_frame", "player_slot").iter_rows()]
        batch = pad(views)                          # NumPy arrays with masks

`pad()` turns the entity sets of several orders into fixed-size arrays (``units_*``,
``features_*``, ``spots_*``, each with a ``*_mask``), ready for ``torch.from_numpy``. The
features of a frame are many (most of them trees and rocks); `pad` keeps the ones nearest
to a point given per order, such as the builder, up to `max_features`, and so for units.

A split's rows are read once, its timelines a game at a time (the files are sorted by
game, so a filter on ``match_id`` reads few row groups). docs/reference/context-dataset.md
describes the files.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path

import numpy as np
import polars as pl

from reason8.context.entities import TIMELINES, GameEntities, TeamView

MAX_UNITS = 512
MAX_FEATURES = 256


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
        return {
            name: pl.scan_parquet(self.directory / "timelines" / name / f"{self.split}.parquet")
            .filter(pl.col("match_id") == match_id)
            .collect()
            for name in TIMELINES
        }

    def _game(self, match_id: int) -> GameEntities:
        return GameEntities(
            self.timelines(match_id),
            self.teams[match_id],
            self.spots.filter(pl.col("map") == self.maps[match_id]),
            self.vocabulary,
            self.extractors,
        )


def _nearest(
    group: dict[str, np.ndarray], centre: tuple[float, float] | None, limit: int
) -> np.ndarray:
    """The indices of up to `limit` entities of `group`, nearest to `centre` first (all of
    them in their order without a centre)."""
    count = group["x"].size
    if centre is None:
        return np.arange(min(count, limit))
    squared = (group["x"] - centre[0]) ** 2 + (group["z"] - centre[1]) ** 2
    if count <= limit:
        return np.argsort(squared, kind="stable")
    nearest = np.argpartition(squared, limit - 1)[:limit]
    return nearest[np.argsort(squared[nearest], kind="stable")]


def _pad_group(
    groups: Sequence[dict[str, np.ndarray]],
    centres: Sequence[tuple[float, float] | None],
    limit: int | None,
    prefix: str,
) -> dict[str, np.ndarray]:
    chosen = [
        _nearest(group, centre, limit if limit is not None else group["x"].size)
        for group, centre in zip(groups, centres, strict=True)
    ]
    width = max([index.size for index in chosen] + [1])
    out: dict[str, np.ndarray] = {}
    for key in groups[0]:
        dtype = groups[0][key].dtype
        array = np.zeros((len(groups), width), dtype=np.float32 if dtype == np.bool_ else dtype)
        for row, (group, index) in enumerate(zip(groups, chosen, strict=True)):
            array[row, : index.size] = group[key][index]
        out[f"{prefix}_{key}"] = array
    mask = np.zeros((len(groups), width), dtype=bool)
    for row, index in enumerate(chosen):
        mask[row, : index.size] = True
    out[f"{prefix}_mask"] = mask
    return out


def pad(
    views: Sequence[TeamView],
    centres: Sequence[tuple[float, float] | None] | None = None,
    max_units: int | None = MAX_UNITS,
    max_features: int | None = MAX_FEATURES,
) -> dict[str, np.ndarray]:
    """The entity sets of `views` as arrays of shape (orders, entities), padded with zeros,
    with a boolean ``<group>_mask`` that marks the entities that are there. Units and
    features beyond `max_units` and `max_features` (None: no limit) are left out, keeping
    those nearest to each order's centre (in `centres`, e.g. the builder's place). Booleans
    become 0.0 and 1.0; NaN (an unknown health) stays NaN. Every spot is kept."""
    if not views:
        raise ValueError("no views to pad")
    centres = list(centres) if centres is not None else [None] * len(views)
    return {
        **_pad_group([view.units for view in views], centres, max_units, "units"),
        **_pad_group([view.features for view in views], centres, max_features, "features"),
        **_pad_group([view.spots for view in views], [None] * len(views), None, "spots"),
    }
