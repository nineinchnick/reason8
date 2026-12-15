"""Tests for `reason8 bot game` (no engine needed)."""

import argparse

import pytest

from reason8.bot.game import (
    add_arguments,
    ai_fields,
    ai_options,
    parse_options,
    team_game_script,
    team_positions,
)
from reason8.game.maps import Layout, SpawnPoint

LAYOUT = Layout(
    2,
    2,
    (
        (
            SpawnPoint(id="P1", x=100, z=200, role="front"),
            SpawnPoint(id="P2", x=300, z=400, role="air"),
        ),
        (
            SpawnPoint(id="P3", x=900, z=800, role="front"),
            SpawnPoint(id="P4", x=700, z=600, role="air"),
        ),
    ),
)


def test_team_positions():
    assert team_positions(LAYOUT) == [(0, "P1"), (0, "P2"), (1, "P3"), (1, "P4")]


def test_team_game_script():
    script = team_game_script(
        map_name="Some Map",
        game="Some Game test-1",
        layout=LAYOUT,
        ais=("Reason8", "BARb"),
        sides=("Armada", "Cortex"),
        seed=7,
        frames=900,
    )
    assert "StartPosType=3;" in script and "FixedRNGSeed=7;" in script
    assert "[TEAM3] { Side=Cortex; Handicap=0; AllyTeam=1; TeamLeader=0; StartPosX=700;" in script
    # players are named by AI and position, and BARb gets its version
    assert "Name=Reason8-P2; ShortName=Reason8; Team=1;" in script
    assert "Name=BARb-P4; ShortName=BARb; Version=stable; Team=3;" in script
    assert "deathmode=neverend;" in script
    assert "deathmode=com;" not in script
    assert "debugcommands=900:quitforce;" in script


def test_team_game_script_full_game_uses_deathmode_com():
    script = team_game_script(
        map_name="Some Map",
        game="Some Game test-1",
        layout=LAYOUT,
        ais=("Reason8", "BARb"),
        sides=("Armada", "Cortex"),
        seed=7,
        frames=90000,
        full_game=True,
    )
    assert "deathmode=com;" in script
    assert "deathmode=neverend;" not in script
    assert "debugcommands=90000:quitforce;" in script


def test_team_game_script_explicit_deathmode_override():
    killall_script = team_game_script(
        map_name="Some Map",
        game="Some Game test-1",
        layout=LAYOUT,
        ais=("Reason8", "BARb"),
        sides=("Armada", "Cortex"),
        seed=7,
        frames=90000,
        full_game=True,
        deathmode="killall",
    )
    assert "deathmode=killall;" in killall_script
    assert "deathmode=com;" not in killall_script

    builders_script = team_game_script(
        map_name="Some Map",
        game="Some Game test-1",
        layout=LAYOUT,
        ais=("Reason8", "BARb"),
        sides=("Armada", "Cortex"),
        seed=7,
        frames=900,
        full_game=False,
        deathmode="builders",
    )
    assert "deathmode=builders;" in builders_script
    assert "deathmode=neverend;" not in builders_script

    with pytest.raises(SystemExit, match="bad deathmode"):
        team_game_script(
            map_name="Some Map",
            game="Some Game test-1",
            layout=LAYOUT,
            ais=("Reason8", "BARb"),
            sides=("Armada", "Cortex"),
            seed=7,
            frames=900,
            deathmode="com; cheating=1",
        )


def test_team_game_script_supports_barb_limited():
    assert ai_fields("BARb") == "ShortName=BARb; Version=stable;"
    assert ai_fields("BARbLimited") == "ShortName=BARbLimited;"
    script = team_game_script(
        map_name="Some Map",
        game="Some Game test-1",
        layout=LAYOUT,
        ais=("Reason8", "BARbLimited"),
        sides=("Armada", "Cortex"),
        seed=7,
        frames=900,
    )
    assert "Name=BARbLimited-P4; ShortName=BARbLimited; Team=3;" in script
    assert "Version=stable;" not in script


def test_bot_game_cli_full_game_flag():
    parser = argparse.ArgumentParser()
    add_arguments(parser)
    default_args = parser.parse_args(["--map", "M", "--game", "G", "--out", "script.txt"])
    assert default_args.full_game is False
    assert default_args.deathmode is None
    full_args = parser.parse_args(
        ["--map", "M", "--game", "G", "--out", "script.txt", "--full-game"]
    )
    assert full_args.full_game is True
    assert full_args.deathmode is None
    override_args = parser.parse_args(
        ["--map", "M", "--game", "G", "--out", "script.txt", "--deathmode", "killall"]
    )
    assert override_args.deathmode == "killall"


def test_team_game_script_with_ai_options():
    script = team_game_script(
        map_name="Some Map",
        game="Some Game test-1",
        layout=LAYOUT,
        ais=("Reason8", "BARb"),
        sides=("Armada", "Cortex"),
        seed=7,
        frames=900,
        options={"skill": "30"},
    )
    # the first ally team's AI only
    assert "ShortName=Reason8; Team=1; [OPTIONS] { skill=30; } }" in script
    assert "Version=stable; Team=3; }" in script


def test_team_game_script_with_options_of_the_second_ally_team():
    script = team_game_script(
        map_name="Some Map",
        game="Some Game test-1",
        layout=LAYOUT,
        ais=("BARb", "Reason8"),
        sides=("Armada", "Cortex"),
        seed=7,
        frames=900,
        options={"reaction_delays": "off"},
        options_ally_team=1,
    )
    assert "ShortName=Reason8; Team=3; [OPTIONS] { reaction_delays=off; } }" in script
    assert "Version=stable; Team=1; }" in script


def test_ai_options_are_checked():
    with pytest.raises(SystemExit, match="bad AI option"):
        ai_options({"skill": "30; cheating=1"})
    with pytest.raises(SystemExit, match="KEY=VALUE"):
        parse_options(["skill"])
    assert parse_options(["a=b", "c=d=e"]) == {"log_inputs": "on", "a": "b", "c": "d=e"}
    with pytest.raises(SystemExit, match="army_control=threats"):
        parse_options(["army_model=on"])


def test_our_games_log_the_inputs_unless_told_otherwise():
    assert parse_options([]) == {"log_inputs": "on"}
    assert parse_options(["log_inputs=off"]) == {"log_inputs": "off"}
