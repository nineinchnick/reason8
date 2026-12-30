import numpy as np
import polars as pl
import pytest

from reason8.bot import events, policy_inputs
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


def _enemy_game(*, sight, moves=True, born=0, transfer=None):
    rows = {
        "units": [(0, 9, "enemy", 1, 400, 100, born, born, transfer, moves)],
        "sight": [(0, 9, 0, *line) for line in sight],
        "places": [(0, 9, 150, 400, 100, 75, 100)] if moves else [],
        "positions": [(0, 9, 180, 400, 100, 60), (0, 9, 270, 400, 100, 40)] if moves else [],
        "health": [] if moves else [(0, 9, 150, 100)],
    }
    if transfer is not None:
        rows["units"].append((0, 9, "enemy", 2, 400, 100, transfer, born, None, moves))
    tables = {
        name: pl.DataFrame(rows.get(name, []), schema=schema, orient="row")
        for name, schema in entities.TIMELINES.items()
    }
    spots = pl.DataFrame(
        schema={"spot": pl.Int32, "x": pl.Float32, "z": pl.Float32, "metal": pl.Float32}
    )
    return entities.GameEntities(
        tables, {0: 0, 1: 1, 2: 1}, spots, ["enemy", entities.RADAR_BLIP], []
    )


def _contact(game, *, frame, health, age, each_second=True):
    logged = events.make(
        "entities",
        frame,
        0,
        unit=7,
        centre=[100, 100],
        units=[[9, 1, 2, -1, 300, 0, health, 100, age, 11]],
    )
    return policy_inputs.compare(
        [logged], game, 0, np.array([True, True]), each_second=each_second
    )["unit_fields_equal"]


@pytest.mark.parametrize("moves", [True, False], ids=["mobile", "structure"])
def test_radar_shows_neither_current_health_nor_the_exports_latest_position(moves):
    game = _enemy_game(sight=[("radar", 140, None)], moves=moves)
    found = _contact(game, frame=290, health=255, age=69)
    assert found["health"] == found["age"] == found["flags"] == 1
    leaked = _contact(game, frame=290, health=40, age=9)
    assert leaked["health"] == leaked["age"] == 0


@pytest.mark.parametrize(("each_second", "health", "age"), [(True, 60, 54), (False, 75, 69)])
def test_radar_retains_the_last_direct_reading_until_coverage_is_lost(each_second, health, age):
    game = _enemy_game(sight=[("los", 120, 200), ("radar", 140, 295), ("radar", 310, None)])
    found = _contact(game, frame=290, health=health, age=age, each_second=each_second)
    assert found["health"] == found["age"] == 1
    reacquired = _contact(game, frame=320, health=255, age=0, each_second=each_second)
    assert reacquired["health"] == reacquired["age"] == 1


def test_format_7_skips_finished_structures_in_direct_sight():
    game = _enemy_game(sight=[("los", 120, 200), ("radar", 140, None)], moves=False)
    found = _contact(game, frame=290, health=255, age=0, each_second=False)
    assert found["health"] == found["age"] == 1


def test_a_transfer_between_enemies_keeps_the_last_direct_reading():
    game = _enemy_game(sight=[("los", 120, 200), ("radar", 140, None)], transfer=220)
    found = _contact(game, frame=290, health=60, age=54)
    assert found["health"] == found["age"] == 1


def test_overlapping_radar_histories_read_each_snapshot_once(monkeypatch):
    game = _enemy_game(sight=[("los", 120, 200), ("radar", 140, None)])
    units_at = game.units_at
    reads = []

    def observed(frame, team):
        reads.append(frame)
        return units_at(frame, team)

    monkeypatch.setattr(game, "units_at", observed)
    decisions = [
        events.make("entities", frame, 0, unit=7, centre=[100, 100], units=[])
        for frame in (260, 290)
    ]
    policy_inputs.compare(decisions, game, 0, np.array([True, True]), each_second=True)
    assert sorted(reads) == [180, 210, 240, 270]


def test_a_new_radar_contact_does_not_inherit_the_previous_units_readings():
    game = _enemy_game(sight=[("radar", 110, None)], born=200)
    found = _contact(game, frame=290, health=255, age=0)
    assert found["health"] == found["age"] == 1


def test_a_logged_blip_cannot_hide_a_unit_in_direct_sight():
    game = _enemy_game(sight=[("radar", 140, None), ("los", 200, None)])
    found = _contact(game, frame=290, health=255, age=69)
    assert found["health"] == found["age"] == found["flags"] == found["type"] == 0
    correct = _contact(game, frame=290, health=40, age=9)
    assert correct["health"] == correct["age"] == 1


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
    zero = events.make("inputs", inputs={"time_s": 1.0})
    legacy = events.make("model", role="policy")
    current = events.make("model", role="policy", map_awareness=True)
    assert not policy_inputs.uses_map_awareness([legacy, zero])
    assert policy_inputs.uses_map_awareness([current, zero])
    assert policy_inputs.uses_map_awareness(
        [legacy, zero, events.make("inputs", inputs={"ally_air": 1})]
    )


# A side of teams 0 and 1 against team 2. Team 0's decision at frame 101 reads the state of 100.
MAP_TYPES = {
    # type: (moves, metal, flies, armed)
    "armpw": (True, 48.0, False, True),
    "armhawk": (True, 150.0, True, True),
    "armllt": (False, 85.0, False, True),
    "coruwmme": (False, 640.0, False, False),
}
ALLY_AIRCRAFT = {"ally_air": 1, "ally_combat_metal": 150}


def _map_differences(units, live, sight=(), state_events=None):
    """What the check makes of decisions at frame 101 that logged the inputs `live`, with an
    allied armpw always there besides `units` (id, type, team, first frame, last frame)."""

    def frame(name, rows):
        return pl.DataFrame(rows, schema=entities.TIMELINES[name], orient="row")

    rows = [
        (0, unit, name, team, 100, 100, begin, begin, end, MAP_TYPES[name][0])
        for unit, name, team, begin, end in [(1, "armpw", 1, 0, None), *units]
    ]
    tables = {
        "units": frame("units", rows),
        "sight": frame("sight", [(0, *line) for line in sight]),
        **{name: frame(name, []) for name in ("places", "features", "reclaim", "work")},
    }
    spots = pl.DataFrame(
        schema={"spot": pl.Int32, "x": pl.Float32, "z": pl.Float32, "metal": pl.Float32}
    )
    game = entities.GameEntities(tables, {0: 0, 1: 0, 2: 1}, spots, list(MAP_TYPES), [])
    moves, metal, flies, armed = (
        np.array(column) for column in zip(*MAP_TYPES.values(), strict=True)
    )
    decisions = [
        events.make("inputs", team=0, frame=101, unit=unit, inputs=inputs)
        for unit, inputs in enumerate(live)
    ]
    return policy_inputs.compare_global_awareness_scalars(
        decisions, game, 0, moves, metal, flies, armed, state_events=state_events
    )


def _logged(**extra):
    base = {"ally_mobile_light": 1, "ally_combat_metal": 48}
    return {name: base.get(name, 0) + extra.get(name, 0) for name in base | extra}


@pytest.mark.parametrize("destroyed", [99, 100])
def test_a_unit_destroyed_as_the_team_was_read_may_still_count(destroyed):
    aircraft = [(5, "armhawk", 1, 0, destroyed)]
    found = _map_differences(aircraft, [_logged(**ALLY_AIRCRAFT), _logged()])
    assert found["first_mismatch"] == {}
    assert found["explained_decisions"] == {"just_destroyed": 1}
    # the raw counts still show the difference
    assert found["equal"]["ally_air"] == 1


@pytest.mark.parametrize(
    ("units", "live"),
    [
        pytest.param([(5, "armhawk", 1, 0, 98)], ALLY_AIRCRAFT, id="destroyed too long ago"),
        pytest.param([(5, "armhawk", 0, 0, 100)], ALLY_AIRCRAFT, id="the team's own"),
        pytest.param([(5, "armhawk", 1, 0, 100)], {"ally_air": 1}, id="counted without its metal"),
        pytest.param(
            [(5, "armhawk", 1, 0, 100)],
            {"ally_mobile_light": 1, "ally_combat_metal": 150},
            id="counted as another kind",
        ),
        pytest.param(
            [(5, "armhawk", 1, 0, 100)],
            {"ally_air": -1, "ally_combat_metal": -150},
            id="missing instead of kept",
        ),
        pytest.param(
            [(5, "armhawk", 1, 0, 100), (5, "armhawk", 0, 100, None)],
            ALLY_AIRCRAFT,
            id="given to the team, not destroyed",
        ),
        pytest.param(
            [(unit, "armhawk", 1, 0, 100) for unit in (5, 6, 7)],
            {"ally_air": 3, "ally_combat_metal": 450},
            id="more units than may explain a decision",
        ),
    ],
)
def test_other_differences_near_a_destroyed_unit_fail(units, live):
    found = _map_differences(units, [_logged(**live)])
    assert found["first_mismatch"].keys() == live.keys()
    assert found["explained_decisions"] == {}


def test_a_cloaked_enemy_can_show_as_it_is_destroyed():
    seen = {"enemy_seen_mobile_light": 1, "enemy_seen_metal": 48}
    found = _map_differences([(5, "armpw", 2, 0, 99)], [_logged(**seen)])
    assert found["first_mismatch"] == {}


@pytest.mark.parametrize(
    ("sight_from", "from_team", "accepted"),
    [
        pytest.param(50, 0, True, id="seen by its builder's side until the capture"),
        pytest.param(60, 0, False, id="seen again after the capture"),
        pytest.param(50, 2, False, id="passed on between enemies"),
    ],
)
def test_sight_of_a_captured_extractor_is_open_until_the_export_confirms_it(
    sight_from, from_team, accepted
):
    given = pl.DataFrame(
        {"kind": ["given"], "frame": [50], "unit_id": [9], "from_team": [from_team], "team": [2]}
    )
    found = _map_differences(
        [(9, "coruwmme", 2, 50, None)],
        [_logged()],
        sight=[(9, 0, "los", sight_from, None)],
        state_events=given,
    )
    assert (not found["first_mismatch"]) == accepted
    assert found["explained_decisions"] == ({"sight_after_capture": 1} if accepted else {})


def test_one_decision_may_be_one_radar_contact_off():
    contact = _logged(enemy_radar_count=1)
    once = _map_differences([], [contact, _logged()])
    assert once["first_mismatch"] == {} and once["radar_flicker_decisions"] == 1
    twice = _map_differences([], [contact, _logged(), contact])
    assert twice["first_mismatch"].keys() == {"enemy_radar_count"}
    two_contacts = _map_differences([], [_logged(enemy_radar_count=2)])
    assert two_contacts["first_mismatch"].keys() == {"enemy_radar_count"}


def test_a_missing_input_fails_even_when_a_destroyed_unit_would_explain_the_rest():
    live = _logged(**ALLY_AIRCRAFT) | {"enemy_seen_air": None}
    found = _map_differences([(5, "armhawk", 1, 0, 100)], [live])
    assert "enemy_seen_air" in found["first_mismatch"]
