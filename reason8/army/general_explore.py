"""The random shifts of the army general's plan under the AI option ``general_explore=blocks``.

The reference of ``ai/native/GeneralExplore.h``: from the seed, the team and the block it
makes the same draw as the library, and from the general's shares and inputs the same
shifted shares (within 0.0001). `docs/research/own-game-army-general.md` says what the
draws are for.

From `FIRST_FRAME` to `END_FRAME` the player's game is cut into blocks of `BLOCK_FRAMES`.
Half the blocks are controls and keep the general's plan. In the others five numbers from
a bell curve, clipped to `MOST_DRAWN`, shift the plan of every class of
`EXPLORED_CLASSES` in the directions of `SHIFTS`, at every decision of the block.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from reason8.army import general

MINUTE = 60 * general.SECOND
FIRST_FRAME = 12 * MINUTE
END_FRAME = 44 * MINUTE
BLOCK_FRAMES = 4 * MINUTE
MOST_DRAWN = 2.0
#: Aircraft, fighters and scouts keep the general's plan.
EXPLORED_CLASSES = ("raider", "assault", "artillery", "antiair", "support", "naval")
#: The four maps a shift favours or avoids, then the plan's own concentration.
MAP_SHIFTS = ("forward", "uncleared_starts", "tower_reach", "enemy_force")
SHIFTS = (*MAP_SHIFTS, "concentration")
#: How far one unit of each draw goes: on the 48 saved games of `army_general_v6` against
#: stock BARb it moves the 60 s prediction 512 map units, half a cell, on average. For
#: `uncleared_starts` that is a draw of +1: the general places next to nothing there, so
#: a negative draw has little to move.
STRENGTHS = (2.07, 2.43, 1.53, 1.04, 0.712)

_WORD = (1 << 64) - 1


@dataclass(frozen=True, kw_only=True)
class Block:
    """What the player's plan is shifted by for one block; nothing in a control block."""

    index: int
    control: bool
    draw: tuple[float, ...]


def block_at(seed: int, team: int, moment: int) -> Block | None:
    """The block of a decision on the state of frame `moment`, None outside the blocks."""
    if not FIRST_FRAME <= moment < END_FRAME:
        return None
    return draw_block(seed, team, (moment - FIRST_FRAME) // BLOCK_FRAMES)


def draw_block(seed: int, team: int, index: int) -> Block:
    """The draw of block `index`: its first random number decides whether it is a control,
    and each following pair gives a shift by the Box-Muller transform."""
    random = _SplitMix64(seed | team << 32 | index << 48)
    if random.uniform() < 0.5:
        return Block(index=index, control=True, draw=(0.0,) * len(SHIFTS))
    return Block(index=index, control=False, draw=tuple(_clipped_normal(random) for _ in SHIFTS))


def _clipped_normal(random: _SplitMix64) -> float:
    radius = math.sqrt(-2.0 * math.log(1.0 - random.uniform()))
    normal = radius * math.cos(2.0 * math.pi * random.uniform())
    return min(max(normal, -MOST_DRAWN), MOST_DRAWN)


class _SplitMix64:
    """Vigna's SplitMix64: a few integer operations, the same in every language."""

    def __init__(self, state: int):
        self.state = state

    def uniform(self) -> float:
        """The next number in [0, 1), from the highest 53 bits."""
        self.state = (self.state + 0x9E3779B97F4A7C15) & _WORD
        mixed = self.state
        mixed = ((mixed ^ mixed >> 30) * 0xBF58476D1CE4E5B9) & _WORD
        mixed = ((mixed ^ mixed >> 27) * 0x94D049BB133111EB) & _WORD
        return ((mixed ^ mixed >> 31) >> 11) / (1 << 53)


def shift_maps(grid: np.ndarray) -> np.ndarray:
    """`MAP_SHIFTS`' maps at a moment, each with mean 0 and standard deviation 1 over the
    map's cells (`MAP_SHIFTS` x cells). `grid` is every channel of the general's inputs
    (`general.CHANNELS` x cells). A map with one value everywhere favours no cell: 0."""

    def channel(name: str) -> np.ndarray:
        return grid[general.CHANNELS.index(name)].astype(np.float64)

    on_map = channel("on_map") > 0
    maps = np.stack(
        [
            channel("front"),
            _with_neighbours(channel("enemy_starts_uncleared") > 0),
            # Juno and strategic missiles reach every cell, so they favour none
            channel("enemy_local_tower_reach"),
            np.maximum(channel("enemy_army"), channel("enemy_remembered_army")),
        ]
    )
    scaled = np.zeros_like(maps)
    for found, values in zip(scaled, maps, strict=True):
        known = values[on_map]
        if known.size and known.min() < known.max():
            found[on_map] = (known - known.mean()) / known.std()
    return scaled


def _with_neighbours(cells: np.ndarray) -> np.ndarray:
    """1 in the cells set and in the eight around each, 0 elsewhere."""
    padded = np.pad(cells.reshape(general.SIDE, general.SIDE), 1)
    windows = np.lib.stride_tricks.sliding_window_view(padded, (3, 3))
    return windows.any(axis=(2, 3)).reshape(general.CELLS).astype(np.float64)


def shifted_shares(
    shares: np.ndarray,
    maps: np.ndarray,
    draw: tuple[float, ...] | np.ndarray,
    strengths: tuple[float, ...] = STRENGTHS,
) -> np.ndarray:
    """The shares after a draw, from the general's (... x cells) and the moment's
    `shift_maps`. The concentration multiplies their logarithms by the exponential of its
    shift, which spreads the plan without ever turning it around."""
    shifts = np.asarray(draw, np.float64) * np.asarray(strengths, np.float64)
    with np.errstate(divide="ignore"):
        log_shares = np.log(np.asarray(shares, np.float64))
    scores = log_shares * math.exp(shifts[-1]) + shifts[:-1] @ maps
    weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return weights / weights.sum(axis=-1, keepdims=True)
