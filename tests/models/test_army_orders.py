import numpy as np
import polars as pl
import pytest
import torch

from reason8.army import general
from tools import army_orders_train as orders

STEP = general.STEP_FRAMES
#: All That Glitters is 6 x 10 cells; a start in the east flips the columns.
COLUMNS, ROWS = 6, 10


def test_answers_are_what_the_player_ordered_in_the_step_after_the_moment(tmp_path, monkeypatch):
    data = _packed(tmp_path, monkeypatch)

    torch.testing.assert_close(
        data.answer_sent, torch.tensor([0.5, 0.0, float("nan")]), equal_nan=True
    )
    # the start in the east flips the columns: 5,000 map units is column 4, column 1 after
    assert data.answer_plans[:, 0].tolist() == [2 * general.SIDE + 1, 2, general.NO_PLAN]
    torch.testing.assert_close(
        data.answer_plan_point[0], torch.tensor([COLUMNS * general.CELL - 5000.0, 2500.0])
    )
    raider = general.PLACED_CLASSES.index("raider")
    assert data.destination_targets(torch.tensor([0]))[0, raider, 2 * general.SIDE + 1] == 1


def test_a_step_sending_exactly_the_reorder_share_reorders(tmp_path, monkeypatch):
    data = _packed(tmp_path, monkeypatch, sent=general.REORDER)
    assert data.reordered(torch.tensor([0])).tolist() == [True]


def test_the_standing_orders_are_the_target_the_step_before_left(tmp_path, monkeypatch):
    data = _packed(tmp_path, monkeypatch)

    assert data.standing(torch.arange(3)).tolist() == [general.NO_PLAN, 2 * general.SIDE + 1, 2]
    assert data.steps(torch.arange(3)).tolist() == [0, 1]
    assert data.reordered(torch.arange(2)).tolist() == [True, False]


def test_destinations_follow_the_target_they_are_given():
    torch.manual_seed(0)
    model = general.ArmyOrders(8, 1, placed_classes=len(general.PLACED_CLASSES)).eval()
    inputs = torch.randn(2, len(general.CHANNELS), general.SIDE, general.SIDE)
    on_map = torch.ones(2, general.CELLS, dtype=torch.bool)

    with torch.no_grad():
        when, plans, near = model(inputs, on_map, plan=torch.tensor([0, 0]))
        same_when, same_plans, far = model(inputs, on_map, plan=torch.tensor([143, 143]))

    torch.testing.assert_close(when, same_when)
    torch.testing.assert_close(plans, same_plans)
    assert not torch.allclose(near, far)
    torch.testing.assert_close(near.exp().sum(2), torch.ones(2, len(general.PLACED_CLASSES)))


def test_a_network_without_the_target_places_the_classes_alone():
    torch.manual_seed(0)
    model = general.ArmyOrders(8, 1, target=False).eval()
    inputs = torch.randn(2, len(general.CHANNELS), general.SIDE, general.SIDE)
    on_map = torch.ones(2, general.CELLS, dtype=torch.bool)
    on_map[:, -1] = False

    with torch.no_grad():
        _, plans, near = model(inputs, on_map, plan=torch.tensor([0, 0]))
        _, _, far = model(inputs, on_map, plan=torch.tensor([142, 142]))

    assert not hasattr(model, "plan_head")
    torch.testing.assert_close(near, far)
    # its plan is where the classes' shares lie, as shares over the cells on the map
    torch.testing.assert_close(plans.exp(), near.exp().mean(1))
    torch.testing.assert_close(plans.exp().sum(1), torch.ones(2))
    assert torch.isinf(plans[:, -1]).all()


def test_a_network_reading_standing_orders_needs_them():
    model = general.ArmyOrders(8, 1, standing=True)
    inputs = torch.zeros(1, len(general.CHANNELS), general.SIDE, general.SIDE)
    on_map = torch.ones(1, general.CELLS, dtype=torch.bool)

    with pytest.raises(ValueError, match="standing orders"):
        model(inputs, on_map)
    model(inputs, on_map, torch.tensor([general.NO_PLAN]))


def test_playing_steps_feeds_the_network_its_own_last_target(tmp_path, monkeypatch):
    data = _packed(tmp_path, monkeypatch)
    model = _Chooser(cells=[7, 9])

    played, _ = orders._play(model, data)

    # the first step reads the player's standing orders, the next the network's own
    assert model.standing == [[general.NO_PLAN], [7]]
    assert played["network_cell"].tolist() == [7, 9]


def test_a_network_reading_where_the_army_is_headed_needs_it():
    model = general.ArmyOrders(8, 1, headed=True)
    inputs = torch.zeros(1, len(general.CHANNELS), general.SIDE, general.SIDE)
    on_map = torch.ones(1, general.CELLS, dtype=torch.bool)
    headed = torch.zeros(1, len(general.PLACED_CLASSES), general.CELLS)

    with pytest.raises(ValueError, match="orders send it"):
        model(inputs, on_map)
    model(inputs, on_map, headed=headed)


def test_playing_steps_feeds_the_network_where_its_own_orders_send_the_army(tmp_path, monkeypatch):
    data = _packed(tmp_path, monkeypatch)
    model = _Chooser(cells=[7, 9], headed=True)

    orders._play(model, data)

    # the first step reads the player's orders, none before it; the next the network's
    # own, which sent the one class the player has, the raiders, to cell 0
    torch.testing.assert_close(model.read[0], data.headed(torch.tensor([0])))
    expected = torch.zeros(1, len(general.PLACED_CLASSES), general.CELLS)
    expected[0, general.PLACED_CLASSES.index("raider"), 0] = 1.0
    torch.testing.assert_close(model.read[1], expected)


def test_the_redirect_weight_weighs_a_class_by_the_metal_sent_elsewhere(tmp_path, monkeypatch):
    data = _packed(tmp_path, monkeypatch)
    model = general.ArmyOrders(8, 1).eval()

    weighed, plain = (
        orders.loss_sums(model, data, torch.tensor([0]), redirect_weight=weight)[1][2].item()
        for weight in (4.0, 0.0)
    )

    # a player's first step has no standing orders: all of the raiders' metal goes anew
    assert (weighed, plain) == (5.0, 1.0)


def test_the_share_sent_elsewhere_is_half_the_difference_of_the_orders():
    headed = torch.zeros(3, 1, 4)
    headed[:2, 0, 0] = 1.0
    actual = torch.zeros(3, 1, 4)
    actual[0, 0, 0] = 1.0  # the same orders
    actual[1, 0, :2] = 0.5  # half sent elsewhere
    actual[2, 0, 3] = 1.0  # no standing orders before

    shares = orders.redirected_shares(headed, actual)

    torch.testing.assert_close(shares, torch.tensor([[0.0], [0.5], [1.0]]))


def test_redirected_metal_is_what_new_orders_send_away_from_across_the_front():
    cells = general.SIDE * general.SIDE
    across = torch.zeros(3, cells, dtype=torch.bool)
    across[:, 13] = True
    before = torch.zeros(3, 1, cells)
    before[:, 0, 13] = 1.0
    after = torch.zeros(3, 1, cells)
    after[0, 0, 14] = 1.0  # the next cell: the same order
    after[1, 0, 100] = 1.0  # far away
    after[2, 0, 13] = 0.25  # a quarter stays
    after[2, 0, 100] = 0.75
    metal = torch.tensor([[100.0], [100.0], [100.0]])

    moved, headed = orders._redirected_across(before, after, metal, across)

    torch.testing.assert_close(moved, torch.tensor([0.0, 100.0, 75.0]))
    torch.testing.assert_close(headed, torch.tensor([100.0, 100.0, 100.0]))


def test_a_step_after_a_gap_reads_the_players_standing_orders(tmp_path, monkeypatch):
    data = _packed(tmp_path, monkeypatch)
    data.frame[1] += general.STEP_FRAMES  # a step without an army between the two
    model = _Chooser(cells=[7])

    orders._play(model, data)

    # both steps are first steps, played together on the player's standing orders
    assert model.standing == [data.standing(torch.tensor([0, 1])).tolist()]


def test_an_army_in_one_place_has_no_second_group(tmp_path, monkeypatch):
    data = _packed(tmp_path, monkeypatch)
    steps = data.steps(torch.arange(data.size))
    usual = pl.DataFrame(
        schema={"map": pl.String, "start": pl.Int64, "minute": pl.Int64, "usual_cell": pl.Int64}
    )
    maps = np.array(["All That Glitters"] * data.size)

    guesses = {series.name: series for series in orders._baselines(data, steps, maps, usual)}

    assert guesses["second_group"].to_list() == [general.NO_PLAN] * len(steps)
    assert all(cell >= 0 for cell in guesses["largest_group"].to_list())


def test_held_out_losses_do_not_depend_on_the_batches(tmp_path, monkeypatch):
    data = _packed(tmp_path, monkeypatch)
    torch.manual_seed(0)
    model = general.ArmyOrders(8, 1).eval()
    pool = data.steps(torch.arange(data.size))

    whole = orders._mean_losses(model, data, pool)
    one_by_one = orders._mean_losses(model, data, pool, batch=1)

    torch.testing.assert_close(one_by_one, whole)


def test_the_destination_loss_covers_the_classes_the_player_still_has(tmp_path, monkeypatch):
    data = _packed(tmp_path, monkeypatch)
    data.class_metal[0, general.PLACED_CLASSES.index("assault")] = 300.0  # died in the step
    model = general.ArmyOrders(8, 1).eval()

    _, counts = orders.loss_sums(model, data, torch.tensor([0]))

    # the raider is all the player sent: one class, not the assault that died
    assert counts.tolist() == [1.0, 1.0, 1.0]


def test_a_share_of_steps_reads_the_networks_own_last_target(tmp_path, monkeypatch):
    data = _packed(tmp_path, monkeypatch)
    steps = torch.tensor([0, 1])
    own = torch.full((data.size,), general.NO_PLAN, dtype=torch.long)
    own[0] = 7

    # a player's first step has no step before it to have left a target of its own
    assert orders._fed_standing(data, steps, own, 1.0).tolist() == [general.NO_PLAN, 7]
    assert orders._fed_standing(data, steps, own, 0.0).tolist() == data.standing(steps).tolist()
    assert orders._fed_standing(data, steps, None, 1.0).tolist() == data.standing(steps).tolist()


def test_the_networks_own_target_is_its_draw_where_it_reorders(tmp_path, monkeypatch):
    data = _packed(tmp_path, monkeypatch)
    model = _Fixed(when=[1.0, -1.0], cell=9)

    own = orders._own_targets(model, data, torch.tensor([0, 1]), seed=0)

    # it reorders at the first step and keeps the target it followed at the second
    assert own[:2].tolist() == [9, data.standing(torch.tensor([1])).item()]
    assert own[2].item() == general.NO_PLAN


def test_a_drawn_target_is_where_the_destinations_are_read(tmp_path, monkeypatch):
    data = _packed(tmp_path, monkeypatch)
    model = _Fixed(when=[1.0], cell=9)

    played, _ = orders._play(model, data, draws=torch.Generator().manual_seed(0))

    assert played["network_cell"].tolist() == [9, 9]
    assert model.plans[1::2] == [[9], [9]]


def test_the_share_left_in_place_counts_the_cells_a_class_stands_on():
    inputs = torch.zeros(1, len(general.CHANNELS), general.SIDE, general.SIDE)
    inputs[0, general.CHANNELS.index("own_raider"), 0, 5] = 1.0
    shares = torch.zeros(1, len(general.PLACED_CLASSES), general.CELLS)
    shares[0, :, 5] = 0.25
    shares[0, :, 6] = 0.75
    metal = torch.zeros(1, len(general.PLACED_CLASSES))
    metal[0, general.PLACED_CLASSES.index("raider")] = 100.0

    share = orders._own_cell_share(inputs, shares, metal)

    torch.testing.assert_close(share, torch.tensor([0.25]))


class _Fixed:
    """A network whose reorders follow `when`, one value per row, and whose plan holds
    only `cell`; it records the main target its destinations are read at."""

    def __init__(self, when, cell):
        self.when = when
        self.cell = cell
        self.headed = False
        self.plans = []

    def eval(self):
        return self

    def __call__(self, inputs, on_map, standing, plan=None, *, headed=None):
        self.plans.append(None if plan is None else plan.tolist())
        batch = len(inputs)
        plans = torch.full((batch, general.CELLS), float("-inf"))
        plans[:, self.cell] = 0
        destinations = torch.full((batch, len(general.PLACED_CLASSES), general.CELLS), -1e4)
        destinations[:, :, 0] = 0
        return torch.tensor((self.when * batch)[:batch]), plans, destinations


class _Chooser:
    """A network that always gives new orders and picks the next of `cells` each call,
    sending every class to cell 0, keeping the standing orders and where they sent the
    army (with `headed`) it was given."""

    def __init__(self, cells, headed=False):
        self.cells = list(cells)
        self.headed = headed
        self.standing = []
        self.read = []

    def __call__(self, inputs, on_map, standing, plan=None, *, headed=None):
        self.standing.append(standing.tolist())
        self.read.append(headed)
        batch = len(inputs)
        plans = torch.full((batch, general.CELLS), -1e4)
        plans[:, self.cells.pop(0)] = 0
        destinations = torch.full((batch, len(general.PLACED_CLASSES), general.CELLS), -1e4)
        destinations[:, :, 0] = 0
        return torch.ones(batch), plans, destinations


def _packed(tmp_path, monkeypatch, sent=0.5):
    """One player's three steps: at the second it sends half its army to (5000, 2500),
    at the third it sends nothing and its target is (3500, 500), column 2 flipped."""
    monkeypatch.setattr(
        general.terrain,
        "cell_terrain",
        lambda name, cell: np.array([[[0.0, 0.0, 1.0]] * 12] * 12, np.float32),
    )
    game = tmp_path / "1"
    game.mkdir()
    frames = [STEP, 2 * STEP, 3 * STEP]
    pl.DataFrame(
        [
            {
                "team": 0,
                "frame": frame,
                "match_id": 1,
                "columns": COLUMNS,
                "rows": ROWS,
                "map": "All That Glitters",
                "tick": False,
                "kinds": [],
                "metal": 200.0,
                "units": 2,
            }
            for frame in frames
        ]
    ).write_parquet(game / "moments.parquet")
    pl.DataFrame([{"team": 0, "ally_team": 0, "x": 5800, "z": 400}]).write_parquet(
        game / "starts.parquet"
    )
    pl.DataFrame([{"ally_team": 0, "spot": 1, "x": 400.0, "z": 9600.0}]).write_parquet(
        game / "enemy_starts.parquet"
    )
    pl.DataFrame(
        [
            {"team": 0, "frame": frame, "cx": 5, "cz": 0, "name": "own_army", "value": 200.0}
            for frame in frames
        ],
        schema_overrides={"value": pl.Float32},
    ).write_parquet(game / "cells.parquet")
    pl.DataFrame(
        [
            {
                "team": 0,
                "frame": frame,
                "cx": 5,
                "cz": 0,
                "class": "raider",
                "is_scout": False,
                "metal": 200.0,
                "horizon": horizon,
            }
            for frame in frames
            for horizon in general.HORIZONS
        ]
    ).write_parquet(game / "targets.parquet")
    answers = [
        (STEP, 1.0, (5000.0, 2500.0)),
        (2 * STEP, sent, (5000.0, 2500.0)),
        (3 * STEP, 0.0, (3500.0, 500.0)),
    ]
    pl.DataFrame(
        [
            {
                "team": 0,
                "frame": frame,
                "army_metal": 200.0,
                "sent_share": sent,
                "plan_x": x,
                "plan_z": z,
                "plan_cx": int(x // general.CELL),
                "plan_cz": int(z // general.CELL),
                "plan_share": 1.0,
                "second_cx": 0,
                "second_cz": 0,
                "second_share": 0.0,
            }
            for frame, sent, (x, z) in answers
        ],
        schema_overrides={"team": pl.Int16, "army_metal": pl.Float32, "sent_share": pl.Float32},
    ).write_parquet(game / "answers.parquet")
    pl.DataFrame(
        [
            {
                "team": 0,
                "frame": frame,
                "is_scout": False,
                "class": "raider",
                "cx": int(x // general.CELL),
                "cz": int(z // general.CELL),
                "metal": 200.0,
            }
            for frame, _, (x, z) in answers
        ],
        schema_overrides={"team": pl.Int16},
    ).write_parquet(game / "destinations.parquet")
    spots = pl.DataFrame({"map": ["All That Glitters"], "x": [400], "z": [400]})
    packed = general.pack(tmp_path, [1], spots, placed_classes=len(general.PLACED_CLASSES))
    return general.OnDevice(packed, torch.device("cpu"))


def test_a_network_behind_the_best_guess_has_a_negative_margin():
    hit, miss = 0, general.CELLS - 1
    table = pl.DataFrame(
        {
            "match_id": [1, 1, 2, 2],
            "changed": [True] * 4,
            "target_x": [general.CELL / 2] * 4,
            "target_z": [general.CELL / 2] * 4,
            "network_cell": [miss, miss, hit, miss],
            "largest_group": [hit] * 4,
            "second_group": [miss] * 4,
            "nearest_enemy": [miss] * 4,
            "usual": [miss] * 4,
        }
    )

    found = orders._target_scores(table)

    assert found["best_baseline"] == "largest_group"
    assert found["margin"]["points"] == pytest.approx(-75.0)
    assert found["margin"]["low"] <= found["margin"]["high"] < 0


def test_the_interval_resamples_whole_games():
    # every change of game 1 is a hit and every one of game 2 a miss: drawing games, a
    # share is 0, a half or 1; drawing steps alone would keep it near a half
    hit, miss = 0, general.CELLS - 1
    table = pl.DataFrame(
        {
            "match_id": [1] * 10 + [2] * 10,
            "changed": [True] * 20,
            "target_x": [general.CELL / 2] * 20,
            "target_z": [general.CELL / 2] * 20,
            "network_cell": [hit] * 10 + [miss] * 10,
            "largest_group": [miss] * 20,
            "second_group": [general.NO_PLAN] * 20,
            "nearest_enemy": [miss] * 20,
            "usual": [miss] * 20,
        }
    )

    found = orders._target_scores(table)

    assert (found["network_cell"]["low"], found["network_cell"]["high"]) == (0.0, 1.0)
    assert found["second_group"]["hits"] == 0.0
