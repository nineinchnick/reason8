"""When the player looks at a builder or factory standing idle, and what a look asks.

At each look the player either leaves the unit idle until the next look or gives it an
order before then. The samples write a row at a look with the state there (`LookRow`),
the policy learns its "leave it" answer from those rows only, and the bot's library
looks on the same grid, which the policy file carries.

The grid is dense early, where most idle stretches end, so that a bot ordering at the
look before a player's order acts about as soon as the player did: every 2 s from 1 s
to 30 s, then every 10 s.
"""

from __future__ import annotations

import bisect
import hashlib
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import polars as pl

from reason8.context.factory_state import FactoryTimeline, IdleCheckpoint

GAME_SPEED = 30


@dataclass(frozen=True)
class LookGrid:
    """Looks at `first_frames` after a unit goes idle, then every `every_frames` after
    the last of them."""

    first_frames: tuple[int, ...]
    every_frames: int

    def __post_init__(self) -> None:
        if not self.first_frames or self.every_frames <= 0:
            raise ValueError("a look grid needs its first looks and a positive interval")
        if list(self.first_frames) != sorted(set(self.first_frames)) or self.first_frames[0] <= 0:
            raise ValueError(f"the first looks must rise from above 0: {self.first_frames}")

    def look(self, index: int) -> int:
        """The frames after going idle of look `index` (0 the first)."""
        if index < len(self.first_frames):
            return self.first_frames[index]
        return self.first_frames[-1] + (index - len(self.first_frames) + 1) * self.every_frames

    def looks_until(self, idle_frames: int) -> list[int]:
        """The looks, in frames after going idle, before `idle_frames`."""
        found = []
        index = 0
        while (frames := self.look(index)) < idle_frames:
            found.append(frames)
            index += 1
        return found

    def last_look(self, idle_frames: int) -> int | None:
        """The latest look at or before `idle_frames` after going idle; none before the
        first."""
        if idle_frames < self.first_frames[0]:
            return None
        if idle_frames <= self.first_frames[-1]:
            return self.first_frames[bisect.bisect_right(self.first_frames, idle_frames) - 1]
        past = (idle_frames - self.first_frames[-1]) // self.every_frames
        return self.first_frames[-1] + past * self.every_frames

    def nearest_looks(self, idle_frames: np.ndarray) -> np.ndarray:
        """The index of the look nearest to each of `idle_frames` after going idle."""
        frames = np.asarray(idle_frames, dtype=np.float64)
        first = np.asarray(self.first_frames, dtype=np.float64)
        later = len(first) - 1 + np.rint((frames - first[-1]) / self.every_frames)
        upper = np.clip(np.searchsorted(first, frames), 1, len(first) - 1)
        nearer_lower = frames - first[upper - 1] < first[upper] - frames
        early = np.where(nearer_lower, upper - 1, upper)
        return np.where(frames > first[-1], later, early).astype(np.int64)

    def to_json(self) -> dict[str, object]:
        return {"first_frames": list(self.first_frames), "every_frames": self.every_frames}

    @classmethod
    def from_json(cls, document: dict) -> LookGrid:
        return cls(
            tuple(int(frames) for frames in document["first_frames"]), int(document["every_frames"])
        )


#: 1 s, then every 2 s to 30 s, then every 10 s.
LOOK_GRID = LookGrid(
    first_frames=(GAME_SPEED, *range(2 * GAME_SPEED, 30 * GAME_SPEED + 1, 2 * GAME_SPEED)),
    every_frames=10 * GAME_SPEED,
)

#: One look in this many is written, by a hash of the game, the unit and the frame; each
#: written row weighs as many. A measure that follows stretches look by look writes all.
LOOK_KEEP_ONE_IN = 8


@dataclass(frozen=True)
class LookRow:
    """A look at a unit idle since `idle_frame`, at `frame`: `left` when it is still idle
    at the next look, not when the player orders it before then, `ordered_after` frames
    after the look; the library draws its order's time within the interval from those."""

    frame: int
    left: bool
    ordered_after: int | None = None


def look_rows(
    grid: LookGrid,
    idle_frame: int,
    until_frame: int,
    *,
    ended_by_order: bool,
) -> list[LookRow]:
    """The looks of a stretch idle from `idle_frame` to `until_frame`. A look whose next
    look is past the stretch's end is written only when the player's order ended it: a
    stretch the unit's death or gift or the game's end cut short tells nothing of
    whether the player would have ordered it before the next look."""
    rows = []
    index = 0
    while (frame := idle_frame + grid.look(index)) < until_frame:
        left = idle_frame + grid.look(index + 1) < until_frame
        if left or ended_by_order:
            rows.append(
                LookRow(frame=frame, left=left, ordered_after=None if left else until_frame - frame)
            )
        index += 1
    return rows


def kept_look(replay: str, unit_id: int, frame: int, keep_one_in: int = LOOK_KEEP_ONE_IN) -> bool:
    """Whether the look at a unit at a frame is one of those written."""
    if keep_one_in <= 0:
        raise ValueError("keep_one_in must be positive")
    digest = hashlib.blake2b(f"look|{replay}|{unit_id}|{frame}".encode(), digest_size=8)
    return int.from_bytes(digest.digest(), "little") % keep_one_in == 0


@dataclass(frozen=True, kw_only=True)
class LookCheckpoint(IdleCheckpoint):
    idle_frame: int


def factory_looks(
    timeline: FactoryTimeline, replay: str, grid: LookGrid, *, keep_one_in: int = LOOK_KEEP_ONE_IN
) -> list[IdleCheckpoint]:
    """The written looks at a game's idle factories."""
    return [
        LookCheckpoint(
            idle_frame=stretch.start_frame,
            team=stretch.team,
            unit_id=stretch.unit_id,
            unit_def=stretch.unit_def,
            builder_unit=stretch.builder_unit,
            frame=row.frame,
            x=stretch.x,
            z=stretch.z,
            left=row.left,
            ordered_after=row.ordered_after,
        )
        for stretch in timeline.idle_intervals
        for row in look_rows(
            grid, stretch.start_frame, stretch.end_frame, ended_by_order=stretch.ended_by_order
        )
        if kept_look(replay, stretch.unit_id, row.frame, keep_one_in)
    ]


def mobile_looks(
    stretches: pl.DataFrame,
    replay: str,
    builder_units: Mapping[str, str],
    grid: LookGrid,
    *,
    keep_one_in: int = LOOK_KEEP_ONE_IN,
) -> list[IdleCheckpoint]:
    """The written looks at a game's idle mobile builders, from their idle stretches
    (`reason8.policy.memory_views_sql.idle_builders`). Their place is the builder's at
    the look, which the samples look up."""
    found = []
    for unit_id, team, unit_def, kind, from_frame, until_frame, ended_by_order in stretches.select(
        "unit_id", "team", "unit_def", "builder_kind", "from_frame", "until_frame", "ended_by_order"
    ).iter_rows():
        for row in look_rows(grid, from_frame, until_frame, ended_by_order=bool(ended_by_order)):
            if not kept_look(replay, unit_id, row.frame, keep_one_in):
                continue
            found.append(
                LookCheckpoint(
                    idle_frame=int(from_frame),
                    team=int(team),
                    unit_id=int(unit_id),
                    unit_def=str(unit_def),
                    builder_unit=builder_units.get(str(unit_def), str(unit_def)),
                    frame=int(row.frame),
                    x=0.0,
                    z=0.0,
                    builder_kind=str(kind),
                    left=row.left,
                    ordered_after=row.ordered_after,
                )
            )
    return found
