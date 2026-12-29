"""Tests for `reason8 eval scenario-from-state` (no engine needed)."""

import argparse

import pytest

from reason8.evaluation import scenario_from_state
from reason8.evaluation.scenario import DEFAULT_LAYOUT, load_scenario
from reason8.evaluation.scenario_from_state import (
    ExtractedTeam,
    block,
    enemy_army,
    is_fighter,
    scenario_text,
    state_at,
)
from reason8.game.unitdefs import UnitDef
from tests.openings.test_contact import write_state

NAMES = ("armcom", "armmex", "armpw", "corcom", "corak", "corck", "armspid", "armscab")
UNIT_NAMES = {str(number): name for number, name in enumerate(NAMES)}
DEF_IDS = {name: int(number) for number, name in UNIT_NAMES.items()}
LASER = {"laser": {"weapontype": "BeamLaser"}}
INTERCEPTOR = {"interceptor": {"weapontype": "StarburstLauncher", "interceptor": 1}}
BUILDER = {"builder": True, "workertime": 150}
UNIT_DEFS = {
    name: UnitDef(name, fields)
    for name, fields in {
        "armcom": BUILDER | {"speed": 37, "customparams": {"iscommander": True}},
        "corcom": BUILDER | {"speed": 37, "customparams": {"iscommander": True}},
        "armmex": {"extractsmetal": 0.001},
        "corck": BUILDER | {"speed": 36, "buildoptions": ["cormex"]},
        "armpw": {"speed": 87, "metalcost": 54, "energycost": 900, "weapondefs": LASER},
        "corak": {"speed": 81, "metalcost": 43, "energycost": 820, "weapondefs": LASER},
        "armspid": BUILDER
        | {
            "speed": 60,
            "canassist": False,
            "metalcost": 250,
            "energycost": 5000,
            "weapondefs": LASER,
        },
        "armscab": {
            "speed": 49,
            "metalcost": 1150,
            "energycost": 30000,
            "weapondefs": INTERCEPTOR,
        },
    }.items()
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
    assert [(found.name, found.x, found.z) for found in team] == [
        ("armmex", 1200, 2200),
        ("armcom", 1010, 2010),
        ("armpw", 1500, 2500),
        ("armpw", 3000, 3000),
    ]
    assert [is_fighter(found, UNIT_DEFS) for found in team] == [False, False, True, True]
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


def test_armies_take_the_webber_and_leave_out_the_mobile_antinuke(tmp_path, monkeypatch, capsys):
    """The state file lists the Webber (`armspid`) as a builder and the antinuke (`armscab`)
    as neither structure nor builder."""

    def army(first_id, team):
        return [
            *made(100, first_id, "armscab", team),
            *made(200, first_id + 1, "armspid", team),
            *made(300, first_id + 2, "armpw", team),
        ]

    header = {**records()[0], "builders": [DEF_IDS[name] for name in ("armcom", "armspid")]}
    lines = [header, *made(0, 1, "armcom", 4), *made(0, 2, "armcom", 12), *army(10, 4)]
    path = write_state(tmp_path / "state.jsonl.gz", [*lines, *army(20, 12)])
    state = state_at(path, 1800)
    assert [found.name for found in enemy_army(state, [12], 200, UNIT_DEFS)] == ["armspid"]
    assert [found.name for found in enemy_army(state, [12], 1e9, UNIT_DEFS)] == ["armspid", "armpw"]

    monkeypatch.setattr(scenario_from_state, "evaluation_unit_defs", lambda *_: UNIT_DEFS)
    out = tmp_path / "webbers.toml"
    scenario_from_state.run(arguments(path, out, enemy_team=[12]))
    worth = f"2 fighters worth {250 + 5000 / 60 + 54 + 900 / 60:,.0f}"
    assert f"{worth}. The enemy: {worth[:10]}" in out.read_text().replace("\n#", "")
    assert worth in capsys.readouterr().out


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
        "extra_team": [],
        "layout": DEFAULT_LAYOUT,
        "enemy_seat": None,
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
    monkeypatch.setattr(scenario_from_state, "evaluation_unit_defs", lambda *_: UNIT_DEFS)
    out = tmp_path / "scenarios" / "push.toml"
    assert scenario_from_state.run(arguments(state_file, out)) == 0
    written = load_scenario(str(out))
    assert written.name == "push" and written.description == 'A push on the "front"'
    assert written.layout == "8v8"
    assert written.bot.seat == 4 and written.enemy.seat == 12
    assert (written.map_name, written.minutes) == ("Some Map 1.0", 5.0)
    assert written.bot.side == "Armada" and written.bot.start == (1010.0, 2010.0)
    assert written.bot.units == (
        ("armmex", 1200.0, 2200.0),
        ("armcom", 1010.0, 2010.0),
        ("armpw", 1500.0, 2500.0),
        ("armpw", 3000.0, 3000.0),
    )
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
    monkeypatch.setattr(scenario_from_state, "evaluation_unit_defs", lambda *_: UNIT_DEFS)
    out = tmp_path / "push.toml"
    scenario_from_state.run(arguments(state_file, out, enemy_value=10.0))
    assert len(load_scenario(str(out)).enemy.units) == 1


def test_run_writes_explicit_1v1_layout(state_file, tmp_path, monkeypatch):
    monkeypatch.setattr(scenario_from_state, "evaluation_unit_defs", lambda *_: UNIT_DEFS)
    out = tmp_path / "legacy_1v1.toml"
    assert scenario_from_state.run(arguments(state_file, out, layout="1v1")) == 0
    written = load_scenario(str(out))
    assert written.layout == "1v1"
    assert written.bot.seat is None and written.enemy.seat is None
    assert 'layout = "1v1"' in out.read_text(encoding="utf-8")


def test_state_at_reads_snapshot_records_at_requested_minute(tmp_path):
    base = records()
    pre_tail = base[:-3]
    tail = base[-3:]
    path = write_state(
        tmp_path / "snapshot_at_minute.jsonl.gz",
        [
            *pre_tail,
            {"t": "p", "f": 1770, "units": [[5, 1600, 2600, 80]]},
            {
                "t": "s",
                "f": 1800,
                "units": [
                    [1, DEF_IDS["armcom"], 4, 1010, 2010, 100, 100],
                    [5, DEF_IDS["armpw"], 4, 2100, 3100, 80, 100],
                ],
            },
            *tail,
        ],
    )
    state = state_at(path, 1800)
    positions = {unit.unit_id: (unit.x, unit.z) for unit in state.of_team(4)}
    assert positions[5] == (2100, 3100)


def test_run_writes_8v8_and_multiseat_scenarios(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(scenario_from_state, "evaluation_unit_defs", lambda *_: UNIT_DEFS)
    base = records()
    multiseat_records = [
        *base[:-3],
        *made(0, 20, "armcom", 5, 2000, 2000),
        *made(350, 21, "armpw", 5, 2100, 2100),
        *made(450, 22, "corak", 12, 9200, 8000),
        *base[-3:],
    ]
    multi_state = write_state(tmp_path / "multi.jsonl.gz", multiseat_records)

    out = tmp_path / "push_8v8.toml"
    assert (
        scenario_from_state.run(
            arguments(multi_state, out, layout="8v8", extra_team=[5], enemy_seat=12)
        )
        == 0
    )
    written = load_scenario(str(out))
    assert written.layout == "8v8"
    assert [team.seat for team in written.bot_teams] == [4, 5]
    assert written.enemy.seat == 12
    assert len(written.bot_teams[0].units) == 4
    assert written.bot_teams[1].units == (("armcom", 2000.0, 2000.0), ("armpw", 2100.0, 2100.0))
    assert len(written.enemy.units) == 4
    text = out.read_text(encoding="utf-8")
    assert "teams 4, 5:" in text
    assert "of teams 4, 5 (" in capsys.readouterr().out

    duplicate_out = tmp_path / "duplicate.toml"
    with pytest.raises(SystemExit, match="duplicate"):
        scenario_from_state.run(
            arguments(multi_state, duplicate_out, layout="8v8", extra_team=[4], enemy_seat=12)
        )
    assert not duplicate_out.exists()

    opposing_out = tmp_path / "opposing.toml"
    with pytest.raises(SystemExit, match="same ally team"):
        scenario_from_state.run(
            arguments(multi_state, opposing_out, layout="8v8", extra_team=[12], enemy_seat=13)
        )
    assert not opposing_out.exists()

    rendered = scenario_text(
        description="Two seats",
        comment=["Two seats"],
        map_name="Some Map 1.0",
        minutes=5.0,
        bot_side="Armada",
        bot_start=(1000.0, 2000.0),
        bot_units=(("armcom", 1000.0, 2000.0),),
        enemy_side="Cortex",
        enemy_start=(9000.0, 8000.0),
        enemy_units=(("corak", 5000.0, 6000.0),),
        order="fight",
        second=30.0,
        path=((1000.0, 2000.0),),
        bot_seat=4,
        extra_bots=(
            ExtractedTeam(
                seat=5,
                side="Armada",
                start=(2000.0, 2000.0),
                units=(("armpw", 2100.0, 2100.0),),
            ),
        ),
        enemy_seat=12,
    )
    assert rendered.count("[[bots]]") == 2 and "seat = 5" in rendered


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"team": 9}, "team 9 has no finished unit at minute 1"),
        ({"enemy_team": [5]}, "no fighters at that minute"),
        ({"enemy_team": [15, 12]}, "enemy team 15 has no unit by minute 1"),
        ({"enemy_second": 1.0}, "--enemy-second must be at least 2"),
        ({"enemy_second": 400.0}, "would not play"),
    ],
)
def test_run_says_what_cannot_be_written(state_file, tmp_path, monkeypatch, changes, message):
    monkeypatch.setattr(scenario_from_state, "evaluation_unit_defs", lambda *_: UNIT_DEFS)
    with pytest.raises(SystemExit, match=message):
        scenario_from_state.run(arguments(state_file, tmp_path / "push.toml", **changes))
    assert not (tmp_path / "push.toml").exists()
