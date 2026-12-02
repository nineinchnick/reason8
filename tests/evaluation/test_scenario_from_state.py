"""Tests for `reason8 eval scenario-from-state` (no engine needed)."""

import argparse

import pytest

from reason8.evaluation import scenario_from_state
from reason8.evaluation.scenario import load_scenario
from reason8.evaluation.scenario_from_state import block, enemy_army, state_at
from reason8.game.unitdefs import UnitDef
from tests.openings.test_contact import write_state

UNIT_NAMES = {"0": "armcom", "1": "armmex", "2": "armpw", "3": "corcom", "4": "corak", "5": "corck"}
DEF_IDS = {name: int(number) for number, name in UNIT_NAMES.items()}
UNIT_DEFS = {
    "armpw": UnitDef("armpw", {"metalcost": 54, "energycost": 900}),
    "corak": UnitDef("corak", {"metalcost": 43, "energycost": 820}),
}
AK_VALUE = 43 + 820 / 60


def unit(kind, frame, unit_id, name, team, x=0, z=0):
    return {"t": kind, "f": frame, "u": unit_id, "d": DEF_IDS[name], "team": team, "x": x, "z": z}


def made(frame, unit_id, name, team, x=0, z=0):
    return [
        unit("created", frame, unit_id, name, team, x, z),
        unit("finished", frame + 10, unit_id, name, team, x, z),
    ]


def records(replay=False):
    header = {
        "t": "header",
        "v": 8,
        "game": "Game 1",
        "map": "Some Map 1.0",
        "replay": replay,
        "unitdefs": UNIT_NAMES,
        "static": [1],
        "builders": [0, 3, 5],
    }
    return [
        header,
        *made(0, 1, "armcom", 4, 1000, 2000),
        *made(0, 2, "corcom", 12, 9000, 8000),
        *made(100, 3, "armmex", 4, 1200, 2200),
        *made(200, 4, "armmex", 4, 1400, 2200),
        *made(300, 5, "armpw", 4, 1040, 2000),
        *made(310, 6, "armpw", 5, 3000, 3000),  # an ally's: not the team's
        unit("created", 500, 7, "armmex", 4, 1600, 2200),  # not finished by the minute
        *made(400, 8, "corak", 12, 9040, 8000),
        *made(410, 9, "corak", 13, 9080, 8000),
        *made(420, 10, "corak", 12, 9120, 8000),
        *made(430, 11, "corck", 12, 9160, 8000),  # a builder: no fighter
        *made(440, 12, "corak", 14, 9200, 8000),  # of a team not taken
        {"t": "p", "f": 600, "units": [[1, 1010, 2010, 100], [5, 1500, 2500, 80], [99, 1, 1, 100]]},
        {**unit("destroyed", 700, 4, "armmex", 4), "built": True},
        {**unit("given", 800, 6, "armpw", 4), "from": 5},
        # after the minute: none of it counts
        {"t": "p", "f": 1900, "units": [[5, 7000, 7000, 80]]},
        {**unit("destroyed", 1900, 3, "armmex", 4), "built": True},
        unit("finished", 1900, 7, "armmex", 4),
    ]


@pytest.fixture
def state_file(tmp_path):
    return write_state(tmp_path / "state.jsonl.gz", records())


def test_state_at_a_frame(state_file):
    state = state_at(state_file, 1800)
    assert (state.map_name, state.game) == ("Some Map 1.0", "Game 1")
    team = state.of_team(4)
    # structures first; units where they stood at the frame; the unit given counts
    assert [(found.name, found.x, found.z) for found in team] == [
        ("armmex", 1200, 2200),
        ("armcom", 1010, 2010),
        ("armpw", 1500, 2500),
        ("armpw", 3000, 3000),
    ]
    assert [found.fighter for found in team] == [False, False, True, True]
    assert state.first_unit[4].name == "armcom" and state.first_unit[12].name == "corcom"


def test_the_state_of_a_replay_is_refused(tmp_path):
    path = write_state(tmp_path / "replay.jsonl.gz", records(replay=True))
    with pytest.raises(SystemExit, match="games of AIs only"):
        state_at(path, 1800)


def test_enemy_army_takes_the_oldest_fighters_up_to_a_value(state_file):
    state = state_at(state_file, 1800)
    assert [found.unit_id for found in enemy_army(state, [12, 13], 1e9, UNIT_DEFS)] == [8, 9, 10]
    assert [found.unit_id for found in enemy_army(state, [12, 13], 60, UNIT_DEFS)] == [8, 9]
    assert [found.unit_id for found in enemy_army(state, [12], 60, UNIT_DEFS)] == [8, 10]
    assert enemy_army(state, [5], 1e9, UNIT_DEFS) == []


def test_block():
    assert block(1, (100, 200)) == [(100, 200)]
    assert block(5, (1000, 2000)) == [
        (952, 1976),
        (1000, 1976),
        (1048, 1976),
        (952, 2024),
        (1000, 2024),
    ]


def arguments(state_file, out, **changes):
    values = {
        "state": state_file,
        "data_dir": "content",
        "team": 4,
        "minute": 1,
        "enemy_team": [12, 13],
        "enemy_value": None,
        "enemy_at": [5000.0, 6000.0],
        "enemy_path": [(1200.0, 2200.0), (1000.0, 2000.0)],
        "enemy_order": "fight",
        "enemy_second": 45.0,
        "minutes": 5.0,
        "description": 'A push on the "front"',
        "out": out,
    }
    return argparse.Namespace(**(values | changes))


def test_run_writes_a_scenario_that_plays(state_file, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(scenario_from_state, "game_unit_defs", lambda data_dir, game: UNIT_DEFS)
    out = tmp_path / "scenarios" / "push.toml"
    assert scenario_from_state.run(arguments(state_file, out)) == 0
    written = load_scenario(str(out))
    assert written.name == "push" and written.description == 'A push on the "front"'
    assert (written.map_name, written.minutes) == ("Some Map 1.0", 5.0)
    assert written.bot.side == "Armada" and written.bot.start == (1010.0, 2010.0)
    assert written.bot.units == (
        ("armmex", 1200.0, 2200.0),
        ("armcom", 1010.0, 2010.0),
        ("armpw", 1500.0, 2500.0),
        ("armpw", 3000.0, 3000.0),
    )
    # the bot's two fighters are worth 138: three of the enemy's reach that
    assert written.enemy.side == "Cortex" and written.enemy.start == (9000.0, 8000.0)
    assert written.enemy.units == (
        ("corak", 4976.0, 5976.0),
        ("corak", 5024.0, 5976.0),
        ("corak", 4976.0, 6024.0),
    )
    assert [
        (order.second, order.kind, order.x, order.queued) for order in written.enemy.orders
    ] == [
        (45.0, "fight", 1200.0, False),
        (45.0, "fight", 1000.0, True),
    ]
    text = out.read_text(encoding="utf-8")
    assert text.startswith(
        '# A push on the "front".\n#\n# Written by `reason8 eval scenario-from-s'
    )
    assert "4 units, 1 of them structures" in text and f"worth {3 * AK_VALUE:,.0f}" in text
    assert "3 fighters worth 170" in capsys.readouterr().out


def test_run_with_a_value_for_the_enemy(state_file, tmp_path, monkeypatch):
    monkeypatch.setattr(scenario_from_state, "game_unit_defs", lambda data_dir, game: UNIT_DEFS)
    out = tmp_path / "push.toml"
    scenario_from_state.run(arguments(state_file, out, enemy_value=10.0))
    assert len(load_scenario(str(out)).enemy.units) == 1


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"team": 9}, "team 9 has no finished unit at minute 1"),
        ({"enemy_team": [5]}, "no fighters at that minute"),
        ({"enemy_second": 1.0}, "--enemy-second must be at least 2"),
        ({"enemy_second": 400.0}, "would not play"),
    ],
)
def test_run_says_what_cannot_be_written(state_file, tmp_path, monkeypatch, changes, message):
    monkeypatch.setattr(scenario_from_state, "game_unit_defs", lambda data_dir, game: UNIT_DEFS)
    with pytest.raises(SystemExit, match=message):
        scenario_from_state.run(arguments(state_file, tmp_path / "push.toml", **changes))
    assert not (tmp_path / "push.toml").exists()
