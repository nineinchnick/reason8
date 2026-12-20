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


def test_compare_global_awareness_scalars_verifies_all_twelve_with_parity():
    from reason8.context import global_awareness

    def frame(name, rows):
        schema = entities.TIMELINES[name]
        return (
            pl.DataFrame(rows, schema=schema, orient="row") if rows else pl.DataFrame(schema=schema)
        )

    # Team 0 (ally_team 0), Team 1 (ally_team 0 -> ALLY), Team 2 (ally_team 1 -> ENEMY)
    # Vocabulary: ["armcom", "armpw", "armfig", "armllt", "armbull", "armbanth", "armsolar"]
    vocabulary = ["armcom", "armpw", "armfig", "armllt", "armbull", "armbanth", "armsolar"]
    type_moves = np.array([True, True, True, False, True, True, False], dtype=bool)
    type_costs = np.array([1200.0, 48.0, 75.0, 85.0, 900.0, 12000.0, 155.0], dtype=np.float32)
    type_can_fly = np.array([False, False, True, False, False, False, False], dtype=bool)
    type_armed = np.array([True, True, True, True, True, True, False], dtype=bool)

    tables = {
        "units": frame(
            "units",
            [
                # Own unit (ignored)
                (0, 1, "armcom", 0, 100, 100, 0, 0, None, True),
                # Ally units (team 1, ally_team 0)
                (0, 2, "armpw", 1, 200, 100, 0, 0, None, True),  # light mobile (48)
                (0, 3, "armbull", 1, 210, 100, 0, 0, None, True),  # heavy mobile (900)
                (0, 4, "armbanth", 1, 220, 100, 0, 0, None, True),  # t3 mobile (12000)
                (0, 5, "armfig", 1, 230, 100, 0, 0, None, True),  # air (75)
                (0, 6, "armllt", 1, 240, 100, 0, 0, None, False),  # armed static (85)
                (0, 7, "armsolar", 1, 250, 100, 0, 0, None, False),  # unarmed static (155)
                # Enemy units (team 2, ally_team 1)
                (0, 10, "armpw", 2, 500, 100, 0, 0, None, True),  # seen light (48)
                (0, 11, "armbull", 2, 510, 100, 0, 0, None, True),  # seen heavy (900)
                (0, 12, "armbanth", 2, 520, 100, 0, 0, None, True),  # seen t3 (12000)
                (0, 13, "armfig", 2, 530, 100, 0, 0, None, True),  # seen air (75)
                (0, 14, "armllt", 2, 540, 100, 0, 0, None, False),  # seen defense (85)
                (0, 15, "armsolar", 2, 550, 100, 0, 0, None, False),  # seen unarmed (155)
                (0, 16, "armpw", 2, 900, 100, 0, 0, None, True),  # radar-only
            ],
        ),
        "places": frame("places", []),
        "features": frame("features", []),
        "reclaim": frame("reclaim", []),
        "sight": frame(
            "sight",
            [
                (0, 10, 0, "los", 0, None),
                (0, 11, 0, "los", 0, None),
                (0, 12, 0, "los", 0, None),
                (0, 13, 0, "los", 0, None),
                (0, 14, 0, "los", 0, None),
                (0, 15, 0, "los", 0, None),
                (0, 16, 0, "radar", 0, None),
            ],
        ),
        "work": frame("work", []),
    }
    spots = pl.DataFrame(
        schema={"spot": pl.Int32, "x": pl.Float32, "z": pl.Float32, "metal": pl.Float32}
    )
    game = entities.GameEntities(tables, {0: 0, 1: 0, 2: 1}, spots, vocabulary, [])

    expected_enemy_metal = 48.0 + 900.0 + 12000.0 + 75.0 + 85.0 + 155.0
    expected_ally_combat = 48.0 + 900.0 + 12000.0 + 75.0 + 85.0
    inputs_line = (
        f"frame 31: armcom 1 commander: inputs "
        f"enemy_seen_mobile_light=1; enemy_seen_mobile_heavy=1; enemy_seen_mobile_t3=1; "
        f"enemy_seen_air=1; enemy_seen_defense=1; enemy_seen_metal={expected_enemy_metal}; "
        f"enemy_radar_count=1; ally_mobile_light=1; ally_mobile_heavy=1; "
        f"ally_mobile_t3=1; ally_air=1; ally_combat_metal={expected_ally_combat}"
    )
    found = policy_inputs.compare_global_awareness_scalars(
        [inputs_line], game, 0, type_moves, type_costs, type_can_fly, type_armed
    )
    assert found["decisions"] == 1
    assert all(
        found["equal_share"][name] == 1.0 for name in global_awareness.GLOBAL_AWARENESS_NUMERIC
    )
    assert all(found["max_diff"][name] == 0.0 for name in global_awareness.GLOBAL_AWARENESS_NUMERIC)

    # Sparse logs omit zero, even when the expected count is nonzero.
    missing = inputs_line.replace("ally_air=1; ", "")
    wrong = inputs_line.replace("ally_air=1;", "ally_air=2;")
    found = policy_inputs.compare_global_awareness_scalars(
        [missing, wrong], game, 0, type_moves, type_costs, type_can_fly, type_armed
    )
    assert found["checked"]["ally_air"] == 2
    assert found["equal"]["ally_air"] == 0
    assert found["first_mismatch"] == {
        "ally_air": {"state_frame": 30, "unit": 1, "live": 0, "replay": 1}
    }


def test_map_input_support_is_decided_per_team_even_when_all_counts_are_zero():
    from reason8.bot import events

    zero = events.make("inputs", inputs={"time_s": 1.0})
    legacy = events.make("model", role="policy")
    current = events.make("model", role="policy", map_awareness=True)
    assert not policy_inputs.uses_map_awareness([legacy, zero])
    assert policy_inputs.uses_map_awareness([current, zero])
    assert policy_inputs.uses_map_awareness(
        [legacy, zero, events.make("inputs", inputs={"ally_air": 1})]
    )


def test_compare_idle_inputs_with_the_samples_queries():
    from reason8.context import factory_state

    # constructor 5 is finished at frame 10, idle from its idle line at 100 until its queue
    # gets two commands at 400; the first done at 500 leaves one, the second at 600 none,
    # and it is idle again from then, through a move no player gave at 700 and its end at
    # 720; factory 8 stands idle from frame 200 by its played-back queue
    raw_game = {
        "game": pl.DataFrame({"game": ["test-1"], "last_frame": [1000]}),
        "events": pl.DataFrame(
            {
                "frame": [10, 100],
                "kind": ["finished", "idle"],
                "unit_id": [5, 5],
                "unit_def": ["armck", "armck"],
                "team": [0, 0],
            }
        ),
        "queues": pl.DataFrame(
            {
                "replay": ["r"] * 5,
                "frame": [400, 500, 600, 700, 720],
                "unit_id": [5] * 5,
                "change": ["set", "drop", "drop", "set", "drop"],
                "dropped": [None, 1, 1, None, 1],
                "orders": [[{"command": 1}, {"command": 2}], [], [], [{"command": 10}], []],
            },
        ),
    }
    builder_types = pl.DataFrame(
        {
            "game": ["older"],
            "unit_def": ["armck"],
            "builder_unit": ["armck"],
            "builder_kind": ["construction"],
            "build_power": [80.0],
            "can_resurrect": [False],
        }
    )
    timeline = factory_state.FactoryTimeline(
        team_frames={},
        team_counts={},
        idle_intervals=[],
        factory_frames={8: [50, 200]},
        factory_states={8: [(0, 1), (0, 2)]},
    )
    lines = [
        # idle for (250 - 100) / 30 = 5 s at the state frame
        "frame 251: armck 5 construction: inputs builder_idle=1; builder_idle_seconds=5",
        # busy from its command at 400: zeros are left out of the line
        "frame 451: armck 5 construction: inputs metal=1",
        # still busy with one order left after the change at 500, which adds none
        "frame 551: armck 5 construction: inputs metal=1",
        # idle from its emptied queue at 600, without an idle line
        "frame 661: armck 5 construction: inputs builder_idle=1; builder_idle_seconds=2",
        # and while the move no player gave stands in its queue
        "frame 711: armck 5 construction: inputs builder_idle=1; builder_idle_seconds=3.6666667",
        # the factory's 3 s, logged as 4: a difference
        "frame 291: armlab 8 factory: inputs builder_idle=1; builder_idle_seconds=4",
    ]
    commands = pl.DataFrame({"frame": [400], "unit_id": [5], "has_move": [False]})
    found = policy_inputs.compare_idle_inputs(lines, raw_game, 0, builder_types, timeline, commands)
    assert found["decisions"] == 6
    assert found["missing"] == 0
    assert found["builder_idle"]["equal"] == 6
    assert found["builder_idle_seconds"]["equal"] == 5
    assert found["builder_idle_seconds"]["max_diff"] == 1.0
    assert [row["builder_id"] for row in found["first_mismatches"]] == [8]


def test_idle_inputs_are_checked_when_every_logged_value_is_zero(monkeypatch, tmp_path):
    from reason8.bot import events
    from reason8.context import factory_state
    from reason8.policy import export

    # a policy that reads the idle inputs, whose lines leave out every zero
    zero = events.make("inputs", inputs={"metal": 1.0})
    policy = tmp_path / "policy.r8onnx"
    monkeypatch.setattr(
        export,
        "read_header",
        lambda path: {"inputs": {"numeric": ["metal", *policy_inputs.IDLE_INPUTS]}},
    )
    assert not policy_inputs.uses_idle_inputs([zero])
    assert policy_inputs.uses_idle_inputs([zero], policy)
    monkeypatch.setattr(export, "read_header", lambda path: {"inputs": {"numeric": ["metal"]}})
    assert not policy_inputs.uses_idle_inputs([zero], policy)

    # the samples have constructor 5 idle from frame 100, the library logged it busy
    raw_game = {
        "game": pl.DataFrame({"game": ["test-1"], "last_frame": [1000]}),
        "events": pl.DataFrame(
            {
                "frame": [10, 100],
                "kind": ["finished", "idle"],
                "unit_id": [5, 5],
                "unit_def": ["armck", "armck"],
                "team": [0, 0],
            }
        ),
        "queues": pl.DataFrame(
            schema={
                "replay": pl.String,
                "frame": pl.Int64,
                "unit_id": pl.Int64,
                "change": pl.String,
                "dropped": pl.Int64,
                "orders": pl.List(pl.Struct({"command": pl.Int64})),
            }
        ),
    }
    builder_types = pl.DataFrame(
        {
            "game": ["test-1"],
            "unit_def": ["armck"],
            "builder_unit": ["armck"],
            "builder_kind": ["construction"],
            "build_power": [80.0],
            "can_resurrect": [False],
        }
    )
    timeline = factory_state.FactoryTimeline(
        team_frames={}, team_counts={}, idle_intervals=[], factory_frames={}, factory_states={}
    )
    lines = ["frame 251: armck 5 construction: inputs metal=1"]
    no_commands = pl.DataFrame(
        schema={"frame": pl.Int32, "unit_id": pl.Int32, "has_move": pl.Boolean}
    )
    found = policy_inputs.compare_idle_inputs(
        lines, raw_game, 0, builder_types, timeline, no_commands
    )
    assert found["decisions"] == 1
    assert found["builder_idle"]["equal"] == 0
    assert [row["builder_id"] for row in found["first_mismatches"]] == [5]


def test_idle_inputs_all_missing_report_no_mismatch_and_count_them():
    from reason8.bot import events

    # the library did not compute them: null in the event file
    missing = events.make(
        "inputs", unit=5, frame=251, inputs={"builder_idle": None, "builder_idle_seconds": None}
    )
    found = policy_inputs.compare_idle_inputs(
        [missing], {}, 0, pl.DataFrame(), None, pl.DataFrame()
    )
    assert found == {"decisions": 0, "missing": 1, "first_mismatches": []}


def test_recorded_commands_come_from_the_demo_as_the_samples_take_them():
    from tests import synthetic

    # the commander of team 0 gets its pregame queue at 5 and the factory orders from 60,
    # through the selection the player made; another unit gets none
    document = synthetic.command_replay().doc
    found = policy_inputs.recorded_commands(document, pl.Series([100, 555], dtype=pl.Int32))
    assert found["unit_id"].unique().to_list() == [100]
    assert found["frame"].to_list()[:2] == [5, 60]
    assert found.columns == ["frame", "unit_id", "has_move"]
