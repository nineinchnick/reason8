import json
from pathlib import Path

import numpy as np
import pytest

from reason8.army import general, general_explore

#: Read by ai/native/test_general_explore.cpp too, so that the library and this reference
#: agree. `write_vectors` makes it again after a change of what they compute.
VECTORS = Path(__file__).parents[1] / "models" / "general_explore.json"
READ_CHANNELS = (
    "on_map",
    "front",
    "enemy_starts_uncleared",
    "enemy_local_tower_reach",
    "enemy_army",
    "enemy_remembered_army",
)


def grid_of(channels: dict[str, np.ndarray]) -> np.ndarray:
    grid = np.zeros((len(general.CHANNELS), general.CELLS), np.float32)
    for name, values in channels.items():
        grid[general.CHANNELS.index(name)] = values
    return grid


def flat_channels(columns: int = general.SIDE) -> dict[str, np.ndarray]:
    """A map of twelve rows on which no cell differs from another."""
    on_map = np.tile(np.arange(general.SIDE) < columns, general.SIDE).astype(np.float32)
    return {name: on_map.copy() for name in READ_CHANNELS}


def random_channels(random: np.random.Generator, columns: int) -> dict[str, np.ndarray]:
    channels = flat_channels(columns)
    on_map = channels["on_map"]
    channels["front"] = random.random(general.CELLS) * on_map
    channels["enemy_starts_uncleared"] = np.zeros(general.CELLS)
    channels["enemy_starts_uncleared"][[columns - 1, 40]] = (1, 2)
    for name in READ_CHANNELS[3:]:
        held = random.random(general.CELLS) < 0.2
        channels[name] = np.log1p(random.random(general.CELLS) * 30) * held * on_map
    # half precision, as the library rounds its inputs
    return {name: values.astype(np.float16).astype(np.float32) for name, values in channels.items()}


def random_plan(random: np.random.Generator, on_map: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore"):
        scores = random.normal(size=general.CELLS) * 3 + np.log(on_map)
    weights = np.exp(scores - scores.max())
    return (weights / weights.sum()).astype(np.float32)


def vectors() -> dict:
    random = np.random.default_rng(163)
    maps = {
        "whole grid": random_channels(random, general.SIDE),
        "narrow map": random_channels(random, 6),
        "no tower known": random_channels(random, 8),
        "every map uniform": flat_channels(),
    }
    maps["no tower known"]["enemy_local_tower_reach"][:] = 0
    draws = [(0.5, -1.25, 1.0, -0.75, 0.3), (-2, 2, -2, 2, -2), (2, 2, 2, 2, 2), (-1, 0, 0, 1, 1)]
    plans = []
    for (name, channels), draw in zip(maps.items(), draws, strict=True):
        plan = random_plan(random, channels["on_map"])
        shifted = general_explore.shifted_shares(
            plan, general_explore.shift_maps(grid_of(channels)), draw
        )
        plans.append(
            {
                "name": name,
                "channels": {key: rounded(values) for key, values in channels.items()},
                "plan": rounded(plan),
                "draw": draw,
                "shifted": rounded(shifted),
            }
        )
    blocks = [
        {"seed": seed, "team": team, "index": block.index, "control": block.control}
        | {"draw": list(block.draw)}
        for seed, team in ((0, 0), (1, 0), (0xFFFFFFFF, 15), (3128432319, 7))
        for block in (general_explore.draw_block(seed, team, index) for index in range(8))
    ]
    return {"strengths": general_explore.STRENGTHS, "blocks": blocks, "plans": plans}


def rounded(values: np.ndarray) -> list[float]:
    return [float(f"{value:.8g}") for value in values]


def write_vectors() -> None:
    VECTORS.write_text(json.dumps(vectors(), indent=1) + "\n", encoding="utf-8")


def test_the_vectors_the_library_is_tested_with_are_the_references():
    stored = json.loads(VECTORS.read_text(encoding="utf-8"))
    made = json.loads(json.dumps(vectors()))
    assert stored["strengths"] == made["strengths"]
    for name, field in (("blocks", "draw"), ("plans", "shifted")):
        for old, new in zip(stored[name], made[name], strict=True):
            assert old.pop(field) == pytest.approx(new.pop(field), abs=1e-7)
            assert old == new


def test_the_random_numbers_are_split_mix_64s():
    random = general_explore._SplitMix64(1234567)
    published = (6457827717110365317, 3203168211198807973, 9817491932198370423)
    assert [random.uniform() for _ in published] == [(word >> 11) / 2**53 for word in published]


def test_blocks_run_from_12_00_to_44_00():
    minute = general_explore.MINUTE

    def index(moment: int) -> int | None:
        block = general_explore.block_at(7, 3, moment)
        return None if block is None else block.index

    assert [index(0), index(12 * minute - 1), index(44 * minute)] == [None] * 3
    assert [index(12 * minute), index(16 * minute - 1), index(16 * minute)] == [0, 0, 1]
    assert index(44 * minute - 1) == 7


def test_half_the_blocks_are_controls_and_the_draws_are_clipped_and_independent():
    blocks = [
        general_explore.draw_block(seed, team, index)
        for seed in range(100)
        for team in range(16)
        for index in range(8)
    ]
    explored = np.array([block.draw for block in blocks if not block.control])
    # within four standard errors
    assert len(explored) / len(blocks) == pytest.approx(0.5, abs=0.018)
    assert np.abs(explored).max() == general_explore.MOST_DRAWN
    assert np.abs(explored.mean(axis=0)).max() < 0.05
    # a bell curve of deviation 1 clipped at 2 has a deviation of 0.959
    assert explored.std(axis=0) == pytest.approx(0.959, abs=0.035)
    assert np.abs(np.corrcoef(explored.T) - np.eye(5)).max() < 0.05
    assert all(block.draw == (0,) * 5 for block in blocks if block.control)


def test_maps_have_unit_spread_over_the_map_and_a_uniform_one_adds_nothing():
    channels = random_channels(np.random.default_rng(1), 6)
    channels["enemy_local_tower_reach"][:] = channels["on_map"] * 2.5
    maps = general_explore.shift_maps(grid_of(channels))
    on_map = channels["on_map"] > 0
    assert maps[[0, 1, 3]][:, on_map].mean(axis=1) == pytest.approx(0, abs=1e-12)
    assert maps[[0, 1, 3]][:, on_map].std(axis=1) == pytest.approx(1)
    assert not maps[:, ~on_map].any()
    assert not maps[2].any()


def test_uncleared_starts_favour_the_cells_around_them():
    channels = flat_channels()
    channels["enemy_starts_uncleared"] = np.zeros(general.CELLS)
    channels["enemy_starts_uncleared"][[0, 5 * general.SIDE + 5]] = 1
    favoured = general_explore.shift_maps(grid_of(channels))[1].reshape(12, 12) > 0
    expected = np.zeros((12, 12), bool)
    expected[0:2, 0:2] = expected[4:7, 4:7] = True
    np.testing.assert_array_equal(favoured, expected)


def test_the_larger_of_the_visible_and_remembered_enemy_counts():
    channels = flat_channels()
    channels["enemy_army"] = np.eye(1, general.CELLS, 3)[0] * 2
    channels["enemy_remembered_army"] = np.eye(1, general.CELLS, 3)[0] + np.eye(1, 144, 9)[0] * 2
    maps = general_explore.shift_maps(grid_of(channels))
    assert maps[3][3] == maps[3][9] > maps[3][0]


@pytest.mark.parametrize(("shift", "sign"), [(s, sign) for s in range(4) for sign in (1, -1)])
def test_a_shift_moves_the_plan_towards_or_away_from_its_map(shift, sign):
    random = np.random.default_rng(2)
    channels = random_channels(random, general.SIDE)
    maps = general_explore.shift_maps(grid_of(channels))
    plan = random_plan(random, channels["on_map"])
    draw = np.eye(5)[shift] * sign
    shifted = general_explore.shifted_shares(plan, maps, draw)
    assert shifted.sum() == pytest.approx(1)
    assert sign * (shifted @ maps[shift] - plan @ maps[shift]) > 0.01


def test_the_concentration_gathers_or_spreads_the_plan_and_keeps_its_order():
    random = np.random.default_rng(3)
    plan = random_plan(random, np.ones(general.CELLS))
    maps = np.zeros((4, general.CELLS))
    gathered = general_explore.shifted_shares(plan, maps, (0, 0, 0, 0, 2))
    spread = general_explore.shifted_shares(plan, maps, (0, 0, 0, 0, -2))
    assert spread.max() < plan.max() < gathered.max()
    for shifted in (gathered, spread):
        np.testing.assert_array_equal(np.argsort(shifted), np.argsort(plan))


def test_a_zero_draw_keeps_the_plan():
    channels = random_channels(np.random.default_rng(4), 6)
    plan = random_plan(np.random.default_rng(5), channels["on_map"])
    maps = general_explore.shift_maps(grid_of(channels))
    np.testing.assert_allclose(
        general_explore.shifted_shares(plan, maps, (0,) * 5), plan, atol=1e-7
    )
