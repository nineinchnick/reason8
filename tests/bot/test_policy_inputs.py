import numpy as np
import polars as pl
import pytest

from reason8.bot import events, factory_looks, policy_inputs
from reason8.context import entities, factory_state
from reason8.policy import export
from reason8.replays.replay import Replay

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


STRIKE_TYPES = ["armcom", "armthund", "armfig"]


def _strike_air_differences(units, live, sight=None, entries=(), written=0):
    """What the check makes of decisions at frame 101 of a builder at (1000, 1000), against
    the enemy `units` (id, type, x, z, last frame) with their places `written` then, all in
    sight unless `sight` is given, and the `entries` (id, frame, x, z) into it."""

    def frame(name, rows):
        return pl.DataFrame(rows, schema=entities.TIMELINES[name], orient="row")

    rows = [(0, 1, "armcom", 0, 1000, 1000, 0, 0, None, True)]
    rows += [(0, unit, name, 2, x, z, 0, 0, end, True) for unit, name, x, z, end in units]
    seen = sight or [(unit, "los", 0) for unit, *_ in units]
    tables = {
        "units": frame("units", rows),
        "sight": frame("sight", [(0, unit, 0, kind, start, None) for unit, kind, start in seen]),
        "places": frame(
            "places", [(0, unit, written, x, z, None, None) for unit, _, x, z, _ in units]
        ),
        "entries": pl.DataFrame(
            [(0, unit, 0, True, start, x, z) for unit, start, x, z in entries],
            schema=entities.ENTRY_SCHEMA,
            orient="row",
        ),
        **{name: frame(name, []) for name in ("features", "reclaim", "work")},
    }
    spots = pl.DataFrame(
        schema={"spot": pl.Int32, "x": pl.Float32, "z": pl.Float32, "metal": pl.Float32}
    )
    game = entities.GameEntities(tables, {0: 0, 2: 1}, spots, STRIKE_TYPES, [])
    names = ("distance", "within_2000", "within_4000")
    records = []
    for unit, values in enumerate(live):
        inputs = {
            f"enemy_strike_air_{name}": value
            for name, value in zip(names, values, strict=True)
            if value != 0
        }
        records += [
            events.make("decision", team=0, frame=101, unit=unit, x=1000.0, z=1000.0),
            events.make("inputs", team=0, frame=101, unit=unit, inputs=inputs),
        ]
    return policy_inputs.compare_strike_air_scalars(
        records, game, 0, np.array([False, True, False])
    )


def test_strike_aircraft_agree_with_the_export_but_for_their_middle():
    units = [(5, "armthund", 1000, 2500, None), (6, "armfig", 1000, 1100, None)]
    found = _strike_air_differences(units, [(1508.0, 1, 1), (1520.0, 1, 1), (1500.0, 0, 1)])
    assert found["decisions"] == found["decisions_with_one_in_sight"] == 3
    assert found["mismatches"] == 2
    assert found["first_mismatch"]["replay"] == {5: 1500.0}


def test_a_strike_aircraft_on_a_limit_may_be_on_either_side():
    units = [(5, "armthund", 1000, 3000, None)]
    found = _strike_air_differences(units, [(1999.6, 1, 1), (2000.4, 0, 1), (2000.4, 0, 0)])
    assert found["mismatches"] == 1
    assert found["first_mismatch"]["unit"] == 2


def test_strike_aircraft_on_radar_only_are_not_told():
    units = [(5, "armthund", 1000, 2500, None)]
    found = _strike_air_differences(units, [(20000.0, 0, 0), (1500.0, 1, 1)], [(5, "radar", 0)])
    assert found["mismatches"] == 1
    assert found["first_mismatch"]["unit"] == 1


def test_a_strike_aircraft_is_where_it_came_into_sight_until_its_next_place():
    # the export has a place at frame 90, 1500 away, from before the team saw the aircraft
    units = [(5, "armthund", 1000, 2500, None)]
    entered = {"sight": [(5, "los", 95)], "entries": [(5, 95, 1000, 2000)]}
    found = _strike_air_differences(units, [(1000.0, 1, 1), (1500.0, 1, 1)], written=90, **entered)
    assert found["mismatches"] == 1
    assert found["first_mismatch"]["replay"] == {5: 1000.0}
    # a place written since is one the team saw
    found = _strike_air_differences(units, [(1000.0, 1, 1), (1500.0, 1, 1)], written=96, **entered)
    assert found["first_mismatch"]["replay"] == {5: 1500.0}


def test_strike_air_left_out_of_the_inputs_is_a_mismatch():
    """The logger leaves zeros out, so a distance that is not there is a distance of 0."""
    found = _strike_air_differences([], [(0, 0, 0), (20000.0, 0, 0)])
    assert found["decisions"] == 2
    assert found["mismatches"] == 1
    assert found["first_mismatch"]["live"]["enemy_strike_air_distance"] == 0


@pytest.mark.parametrize(
    "place", [None, {"x": 1000.0}, {"z": 1000.0}, {"x": [1000.0], "z": 1000.0}, {"x": 1, "z": "?"}]
)
@pytest.mark.parametrize("kind", ["decision", "factory_check"])
def test_strike_air_without_the_place_of_its_builder_is_a_mismatch(kind, place):
    records = [events.make("inputs", team=0, frame=101, unit=3, inputs={})]
    if place is not None:
        records.insert(0, events.make(kind, team=0, frame=101, unit=3, **place))
    found = policy_inputs.compare_strike_air_scalars(records, None, 0, np.zeros(1, bool))
    assert "no decision" in found["first_mismatch"]["replay"]


def test_the_model_says_whether_strike_air_is_read_not_the_logged_inputs(tmp_path):
    inputs = events.make("inputs", role="policy", inputs={"metal": 1.0})
    says = {flag: events.make("model", role="policy", strike_air=flag) for flag in (True, False)}
    assert policy_inputs.reads_strike_air([says[True], inputs])
    assert not policy_inputs.reads_strike_air([says[False], inputs])
    assert not policy_inputs.reads_strike_air([inputs])

    model, definition = export.synthetic_model()
    definition = {
        **definition,
        "numeric": [*definition["numeric"][1:], "enemy_strike_air_distance"],
    }
    path = tmp_path / "played.r8onnx"
    export.write_file(path, model, definition, {"name": "test", "skill_quantiles": {}})
    # the file counts even when the library did not see the input in it
    assert policy_inputs.reads_strike_air([says[False], inputs], path)
    # unless the team played another one
    other = events.make("model", role="policy", strike_air=False, sha256="0" * 64)
    assert not policy_inputs.reads_strike_air([other, inputs], path)


@pytest.mark.parametrize(("destroyed", "mismatches"), [(99, 0), (100, 0), (98, 1)])
def test_a_strike_aircraft_shot_down_as_the_team_was_read_may_still_count(destroyed, mismatches):
    units = [(5, "armthund", 1000, 2500, destroyed), (6, "armthund", 1000, 4500, None)]
    found = _strike_air_differences(units, [(3500.0, 0, 1), (1500.0, 1, 2)])
    assert found["mismatches"] == mismatches
    assert found["just_destroyed_decisions"] == 1 - mismatches


def test_a_check_of_a_running_factory_tells_where_it_is():
    check = events.make("factory_check", team=0, frame=101, unit=7, x=1000.0, z=1000.0)
    inputs = {"enemy_strike_air_distance": 20000.0}
    logged = events.make("inputs", team=0, frame=101, unit=7, inputs=inputs)
    no_units = {
        name: pl.DataFrame(schema=entities.TIMELINES[name])
        for name in ("units", "sight", "places", "features", "reclaim", "work")
    }
    spots = pl.DataFrame(
        schema={"spot": pl.Int32, "x": pl.Float32, "z": pl.Float32, "metal": pl.Float32}
    )
    game = entities.GameEntities(no_units, {0: 0}, spots, STRIKE_TYPES, [])
    strikes = np.array([False, True, False])
    found = policy_inputs.compare_strike_air_scalars([check, logged], game, 0, strikes)
    assert (found["decisions"], found["mismatches"]) == (1, 0)


FACTORY = 10


def _command(frame, name, *opts, team=0, **fields):
    return {
        "type": "cmd",
        "frame": frame,
        "team": team,
        "player": 255,
        "via": "AICOMMAND",
        "cmd": name,
        "units": [FACTORY],
        "opts": list(opts),
        **fields,
    }


def _factory_playback(commands, given=()):
    """The playback of team 0's factory from the `commands` in a replay, finished at frame 5
    and `given` to other teams, as (frame, team)."""
    replay = Replay({"format": "test", "events": commands})
    orders, repeats = policy_inputs._replayed_factory_orders(replay)
    events_table = pl.DataFrame(
        [
            (0, "created", FACTORY, "armlab", 0, None, 0.0, 0.0),
            (5, "finished", FACTORY, "armlab", 0, None, 0.0, 0.0),
            *((frame, "given", FACTORY, "armlab", team, None, 0.0, 0.0) for frame, team in given),
        ],
        schema=["frame", "kind", "unit_id", "unit_def", "team", "builder", "x", "z"],
        orient="row",
    )
    return factory_state.play_back_factories(
        events_table, orders, {"armlab"}, {0: 0, 1: 0, 2: 1}, 5000, repeats
    )


def test_a_replays_clicks_fill_and_empty_the_queue():
    place = [512.0, 0.0, 512.0, 0.0]  # the bot sends one with every click
    timeline = _factory_playback(
        [
            _command(20, "BUILD", "shift", unit="armpw", params=place),
            _command(30, "BUILD", "right", "shift", "ctrl", unit="armpw", params=place),
        ]
    )
    assert [timeline.counts_at(0, frame) for frame in (10, 20, 30)] == [(0, 1), (1, 0), (0, 1)]


@pytest.mark.parametrize(("receiver", "keeps"), [(1, True), (2, False)])
def test_a_factory_given_to_an_ally_keeps_what_its_owner_before_ordered(receiver, keeps):
    commands = [_command(20, "REPEAT", params=[1.0]), _command(30, "BUILD", "alt", unit="armpw")]
    timeline = _factory_playback(commands, given=[(100, receiver)])
    inputs = {"factory_repeat": 1} if keeps else {}
    decision = events.make("inputs", team=receiver, frame=601, unit=FACTORY, inputs=inputs)
    found = policy_inputs.compare_factory_repeat([decision], timeline)
    assert (found["decisions_on_repeat"], found["mismatches"]) == (int(keeps), 0)
    assert timeline.counts_at(receiver, 600) == ((1, 0) if keeps else (0, 1))


def test_a_persons_clicks_go_to_what_the_person_has_selected():
    """A factory a person fills and gives to the bot keeps its queue and its repeat. The
    replay names no units with the person's clicks."""
    person = {"player": 3, "via": "COMMAND", "units": None}

    def select(player, *units, frame=10):
        return {"type": "select", "frame": frame, "player": player, "units": list(units)}

    def played(*events_before, given=((100, 1),)):
        clicks = [
            _command(20, "REPEAT", params=[1.0], **person),
            _command(30, "BUILD", unit="armpw", **person),
        ]
        timeline = _factory_playback([*events_before, *clicks], given=given)
        on = policy_inputs.compare_factory_repeat(
            [events.make("inputs", team=1, frame=601, unit=FACTORY, inputs={"factory_repeat": 1})],
            timeline,
        )
        return timeline.counts_at(1, 600), on["mismatches"]

    filled, empty = ((1, 0), 0), ((0, 1), 1)
    assert played(select(3, 99, FACTORY)) == filled
    assert played(select(3, FACTORY), select(4, 99)) == filled  # another player's selection
    assert played(select(3, FACTORY), select(3)) == empty
    assert played(select(4, FACTORY)) == empty
    assert played() == empty


def test_clicks_and_switches_of_one_frame_are_played_in_the_order_of_the_stream():
    switch, click = _command(20, "REPEAT", params=[1.0]), _command(20, "BUILD", "alt", unit="armpw")
    placed = _command(20, "INSERT", inner={"cmd": "BUILD", "unit": "armpw", "opts": ["alt"]})

    def in_stream(*commands):
        replay = Replay({"format": "test", "events": list(commands)})
        orders, switches = policy_inputs._replayed_factory_orders(replay)
        return orders.select("seq", "alt", "inserted").rows(), switches["seq"].to_list()

    assert in_stream(switch, click) == ([(1, True, False)], [0])
    assert in_stream(click, switch, placed) == ([(0, True, False), (2, True, True)], [1])


def test_the_repeat_the_policy_read_is_that_of_the_replay_before_the_decision():
    timeline = _factory_playback(
        [
            _command(20, "REPEAT", params=[1.0]),
            _command(50, "REPEAT", params=[0.0]),
        ]
    )

    def compared(*decisions):
        return policy_inputs.compare_factory_repeat(
            [
                events.make("inputs", team=0, frame=frame, unit=unit, inputs=inputs)
                for frame, unit, inputs in decisions
            ],
            timeline,
        )

    on, off = {"factory_repeat": 1}, {}
    found = compared((20, FACTORY, off), (21, FACTORY, on), (51, FACTORY, off), (30, 99, off))
    assert found == {
        "decisions": 4,
        "decisions_on_repeat": 1,
        "mismatches": 0,
        "first_mismatch": None,
    }
    wrong = compared((21, FACTORY, off), (51, FACTORY, on), (30, 99, on))
    assert wrong["mismatches"] == 3
    assert wrong["first_mismatch"] == {"state_frame": 20, "unit": FACTORY, "live": 0, "replay": 1}
    missing = compared((21, FACTORY, {"factory_repeat": None}))
    assert missing["mismatches"] == 1


def _look(frame, unit=FACTORY, **fields):
    return events.make("factory_check", team=0, frame=frame, unit=unit, **fields)


def test_every_check_of_a_factory_on_repeat_has_to_be_there():
    timeline = _factory_playback(
        [
            _command(100, "REPEAT", params=[1.0]),
            _command(100, "BUILD", unit="armpw"),
            _command(3000, "BUILD", unit="armck"),  # a visit: the next check is 450 frames later
        ]
    )

    def compared(*frames, team=0, last_frame=4000):
        looks = [_look(frame) for frame in frames]
        return factory_looks.compare_checks(looks, timeline, team, last_frame)

    # due at 550, 1450 and 2350, then at 3450
    on_time = compared(550, 1450, 2350, 3450)
    assert on_time == {"due": 4, "missed": 0, "first_missed": None}
    assert compared(540, 1440, 2340, 3450)["missed"] == 0  # the visit counted a little earlier
    assert compared(550, 2350, 3450) == {
        "due": 4,
        "missed": 1,
        "first_missed": {"frame": 1450, "unit": FACTORY},
    }
    none = compared()
    assert (none["missed"], none["first_missed"]) == (4, {"frame": 550, "unit": FACTORY})
    # nor does a check after the visit stand for the one before it
    late = _factory_playback(
        [
            _command(100, "REPEAT", params=[1.0]),
            _command(100, "BUILD", unit="armpw"),
            _command(555, "BUILD", unit="armck"),
        ]
    )

    def before_the_visit(*frames, last_frame=900):
        looks = [_look(frame) for frame in frames]
        return factory_looks.compare_checks(looks, late, 0, last_frame)

    assert before_the_visit(550) == {"due": 1, "missed": 0, "first_missed": None}
    assert before_the_visit(540)["missed"] == 0
    for frames in ((), (560,)):
        assert before_the_visit(*frames)["first_missed"] == {"frame": 550, "unit": FACTORY}
    # the event file ends before the check had to come
    assert before_the_visit(last_frame=555)["due"] == 0
    # what the event file does not reach is not missing, nor is another team's factory
    assert compared(550, last_frame=1460) == {"due": 1, "missed": 0, "first_missed": None}
    assert compared(team=1)["due"] == 0


def test_the_file_a_team_played_says_what_it_answers_about_queues(tmp_path):
    everything = {"change", "replace", "repeat"}
    says_all = events.make("model", role="policy", queue_answers=sorted(everything))
    says_none = events.make("model", role="policy", queue_answers=[])
    looks = [_look(31, p=0.5), events.make("factory_queue", frame=31, unit=FACTORY, p_repeat=0.5)]
    # a library that writes no look does not pass for a policy without the answers
    assert policy_inputs.queue_answers([says_all]) == everything
    assert policy_inputs.queue_answers([says_none]) == set()
    assert policy_inputs.queue_answers(looks) == {"change", "repeat"}  # an older log
    assert policy_inputs.queue_answers([]) == set()

    file = export.FACTORY_VECTORS.with_name("policy_factory_vectors.r8onnx")
    assert policy_inputs.queue_answers([says_none], file) == everything
    other = events.make("model", role="policy", queue_answers=[], sha256="0" * 64)
    assert policy_inputs.queue_answers([other], file) == set()
    assert policy_inputs.plays_another_policy([other], file)
    assert not policy_inputs.plays_another_policy([says_none], file)


def test_a_policy_that_reads_repeat_is_known_without_the_input_in_the_log():
    says = {
        reads: events.make("model", role="policy", factory_repeat=reads) for reads in (True, False)
    }
    inputs = events.make("inputs", frame=31, unit=FACTORY, inputs={"factory_repeat": 1})
    assert policy_inputs.reads_factory_repeat([says[True]])
    assert not policy_inputs.reads_factory_repeat([says[False], inputs])
    assert policy_inputs.reads_factory_repeat([inputs])
    assert not policy_inputs.reads_factory_repeat([])
