import numpy as np
import polars as pl

from reason8.bot import policy_inputs
from reason8.context import entities

LINE = (
    "frame 31: armcom 7 commander: entities at 100 100; units 7:0:0:0:0:0:100:100:15:15 "
    "9:1:2:-1:300:0:255:100:0:3; features 40:-50:0:12.5:0:-1; spots 0:900:0:9.01562:1"
)


def test_parse_entities():
    found = policy_inputs.parse_entities(LINE.split("entities at ")[1])
    assert found["centre"] == (100.0, 100.0)
    assert found["units"][9] == {
        "type": 1,
        "side": 2,
        "task": -1,
        "dx": 300,
        "dz": 0,
        "health": 255,
        "build": 100,
        "age": 0,
        "flags": 3,
    }
    assert found["features"][40]["metal"] == 12.5
    assert found["spots"] == [{"index": 0, "dx": 900, "dz": 0, "metal": 9.01562, "state": 1}]


def _game() -> entities.GameEntities:
    def frame(name, rows):
        schema = entities.TIMELINES[name]
        return (
            pl.DataFrame(rows, schema=schema, orient="row") if rows else pl.DataFrame(schema=schema)
        )

    units = [
        (0, 7, "armcom", 0, 100, 100, 0, 0, None, True),
        (0, 9, "armmex", 1, 400, 100, 0, 0, None, False),
    ]
    sight = [(0, 9, 0, "los", 10, None)]
    features = [(0, 40, "rock", 50, 100, 0, None, 12.5, 0.0, None)]
    tables = {
        "units": frame("units", units),
        "places": frame("places", [(0, 7, 0, 100, 100, 100, 100)]),
        "features": frame("features", features),
        "reclaim": frame("reclaim", []),
        "sight": frame("sight", sight),
        "work": frame("work", [(0, 7, 0, "none", None, None)]),
    }
    spots = pl.DataFrame({"spot": [0], "x": [1000.0], "z": [100.0], "metal": [9.019176]})
    return entities.GameEntities(tables, {0: 0, 1: 1}, spots, ["armcom", "armmex"], ["armmex"])


def test_compare_counts_what_differs():
    type_moves = np.array([True, False])
    found = policy_inputs.compare([LINE], _game(), 0, type_moves)
    assert found["decisions"] == 1 and found["units_in_both"] == 2
    shares = found["unit_fields_equal_share"]
    assert shares["side"] == shares["age"] == shares["health"] == shares["task"] == 1.0
    # the enemy extractor is in the team's sight in the export, logged as on radar only
    assert shares["flags"] == 0.5
    assert found["features_in_both"] == 1 and found["feature_fields_equal_share"]["metal"] == 1.0
    # the export has no extractor on the spot, the log the team's own
    assert found["spots_matched"] == 1 and found["spot_states_equal_share"] == 0.0
    assert found["spot_metal_equal_share"] == 1.0


def test_compare_v5_scalars_verifies_all_five_with_parity():
    from reason8.context import factory_state

    def frame(name, rows):
        schema = entities.TIMELINES[name]
        return (
            pl.DataFrame(rows, schema=schema, orient="row") if rows else pl.DataFrame(schema=schema)
        )

    # Team 0 has 1 finished armlab (id 10), 1 unfinished armshltx (id 20, build_pct=40%),
    # and 1 unfinished armmex (id 30, build_pct=50%).
    tables = {
        "units": frame(
            "units",
            [
                (0, 10, "armlab", 0, 100, 100, 0, 10, None, False),
                (0, 20, "armshltx", 0, 200, 100, 20, None, None, False),
                (0, 30, "armmex", 0, 300, 100, 20, None, None, False),
            ],
        ),
        "places": frame("places", []),
        "builds": pl.DataFrame(
            [(0, 20, 30, 40), (0, 30, 30, 50)],
            schema=entities.BUILD_SCHEMA,
            orient="row",
        ),
        "features": frame("features", []),
        "reclaim": frame("reclaim", []),
        "sight": frame("sight", []),
        "work": frame("work", []),
    }
    spots = pl.DataFrame(
        schema={"spot": pl.Int32, "x": pl.Float32, "z": pl.Float32, "metal": pl.Float32}
    )
    game = entities.GameEntities(
        tables, {0: 0}, spots, ["armlab", "armshltx", "armmex"], ["armmex"]
    )
    type_moves = np.array([False, False, False], dtype=bool)
    type_costs = np.array([500.0, 7900.0, 50.0], dtype=np.float32)
    timeline = factory_state.FactoryTimeline(
        team_frames={0: [10]}, team_counts={0: [(0, 1)]}, idle_intervals=[]
    )
    resources = pl.DataFrame({"frame": [30], "team": [0], "metal_income": [40.0]})

    expected_rem = 7900.0 * 0.60 + 50.0 * 0.50  # 4765.0
    expected_sec = expected_rem / 40.0  # 119.125
    inputs_line = (
        f"frame 31: armlab 10 factory: inputs metal_income=40; "
        f"unfinished_metal_remaining={expected_rem}; unfinished_heavy_count=1; "
        f"unfinished_metal_seconds={expected_sec}; busy_factories=0; idle_factories=1"
    )
    found = policy_inputs.compare_v5_scalars(
        [inputs_line],
        game,
        0,
        type_moves,
        type_costs,
        factory_timeline=timeline,
        resources=resources,
    )
    assert found["decisions"] == 1
    assert all(found["equal_share"][name] == 1.0 for name in factory_state.V5_NUMERIC)
    assert all(found["max_diff"][name] == 0.0 for name in factory_state.V5_NUMERIC)
