"""Tests for `reason8 bot game` (no engine needed)."""

import argparse
from decimal import Decimal
from pathlib import Path

import pytest

from reason8.bot.game import (
    MenuOption,
    NumberRange,
    add_arguments,
    ai_fields,
    ai_options,
    menu_options,
    parse_options,
    run,
    team_game_script,
    team_positions,
)
from reason8.game.maps import Layout, SpawnPoint

REPO_MENU = Path(__file__).parents[2] / "ai/Reason8/AIOptions.lua"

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


MENU = """-- { key = 'commented', type = 'string' },
--[[ { key = 'commented_block' }, ]]
--[=[ { key = 'long_comment' }, ]] still a comment, { key = 'second' }, ]=]
local options = {
	{ key = 'performance', type = 'section' },
	{ -- a list, whose values have keys as well
		key    = 'mode',
		desc   = 'Braces } in \\'text\\' { and key = "text"',
		type   = -- of the choice below
			--[==[ not 'string' ]==] 'list',
		items  = { { key = 'fast' }, { key = 'slow' } },
	},
	{ key = "branch_only", type = 'string', def = '', desc = [=[ a ]] } { b ]=] },
	{ key = 'cap', type = 'number', def = 16 },
	{ key = 'lean', type = 'number', def = 0.5, min = -1.0, max = 2, step = 0.1 },
}
return options
"""


def install_menu(engine: Path, ai: str, menu: str, *, version: str = "0.1") -> None:
    folder = engine / "AI/Skirmish" / ai / version
    folder.mkdir(parents=True)
    (folder / "AIOptions.lua").write_text(menu)
    info = {"shortName": ai, "version": version}
    fields = (f"{{ key = '{key}', value = '{value}' }}" for key, value in info.items())
    (folder / "AIInfo.lua").write_text(f"return {{ {', '.join(fields)} }}")


def test_a_menu_is_read_without_its_comments_and_headings():
    assert menu_options(MENU) == {
        "mode": MenuOption("list", ("fast", "slow")),
        "branch_only": MenuOption("string"),
        "cap": MenuOption("number", numbers=NumberRange(default=Decimal(16))),
        "lean": MenuOption(
            "number",
            numbers=NumberRange(
                default=Decimal("0.5"), least=Decimal(-1), most=Decimal(2), step=Decimal("0.1")
            ),
        ),
    }


def test_the_committed_menu_is_read_whole():
    menu = menu_options(REPO_MENU.read_text())
    assert menu["reaction_delays"] == MenuOption("list", ("on", "off"))
    assert menu["army_control"] == MenuOption("list", ("barb", "threats", "general"))
    assert menu["general_retreat_cut"] == MenuOption("string")
    assert menu["comm_merge"] == MenuOption("bool")
    assert "performance" not in menu  # a section
    assert all(option.values for option in menu.values() if option.kind == "list")


def test_an_option_the_installed_ai_does_not_have_is_refused(tmp_path):
    install_menu(tmp_path, "Reason8", MENU)
    install_menu(tmp_path, "Other", REPO_MENU.read_text())

    def parse(*options, ai="Reason8"):
        return parse_options(options, engine_dir=tmp_path, ai=ai)

    assert parse("mode=slow", "branch_only=d-e") == {
        "log_inputs": "on",
        "mode": "slow",
        "branch_only": "d-e",
    }
    for deleted_or_misspelled in ("mod=slow", "army_model=on", "fast=1", "performance=1"):
        with pytest.raises(SystemExit, match=r"has no option .*branch_only, cap, lean, mode"):
            parse(deleted_or_misspelled)
    with pytest.raises(SystemExit, match="has no option 'branch_only'"):
        parse("branch_only=x", ai="Other")
    with pytest.raises(SystemExit, match="KEY=VALUE"):
        parse("mode")
    with pytest.raises(SystemExit, match="unique Missing installation"):
        parse("mode=slow", ai="Missing")


@pytest.mark.parametrize(
    ("option", "reason"),
    [
        pytest.param("reaction_delays=of", "one of on, off", id="misspelled"),
        pytest.param("army_control=player", "one of barb, threats, general", id="removed"),
        pytest.param("reaction_delays=", "one of on, off", id="empty list"),
        pytest.param("batch_cap=", "only a text option can be empty", id="empty number"),
        pytest.param("batch_cap=oops", "a number at least 1 at most 16", id="no number"),
        pytest.param("batch_cap=nan", "a number at least 1", id="not a number"),
        pytest.param("batch_cap=0", "a number at least 1", id="below the range"),
        pytest.param("batch_cap=17", "at most 16", id="above the range"),
        pytest.param("batch_cap=2.5", "in steps of 1 from 16", id="between steps"),
        pytest.param("skill=30; cheating=1", "bad AI option skill=", id="another option inside"),
    ],
)
def test_a_value_the_option_does_not_take_is_refused(tmp_path, option, reason):
    install_menu(tmp_path, "Reason8", REPO_MENU.read_text())
    with pytest.raises(SystemExit, match=reason):
        parse_options([option], engine_dir=tmp_path, ai="Reason8")


@pytest.mark.parametrize("value", ["1", "7", "16", "16.0"])
def test_a_number_within_the_menus_range_is_taken(tmp_path, value):
    install_menu(tmp_path, "Reason8", REPO_MENU.read_text())
    options = parse_options([f"batch_cap={value}"], engine_dir=tmp_path, ai="Reason8")
    assert options["batch_cap"] == value


def test_a_number_is_held_to_what_its_own_menu_says(tmp_path):
    install_menu(tmp_path, "Reason8", MENU)
    for option in ("cap=-3.75", "lean=-1", "lean=0.3", "lean=2.0"):
        parse_options([option], engine_dir=tmp_path, ai="Reason8")
    for option in ("cap=1e3", "lean=-1.1", "lean=2.1", "lean=0.35"):
        with pytest.raises(SystemExit, match="expected a number"):
            parse_options([option], engine_dir=tmp_path, ai="Reason8")


def test_an_empty_option_clears_an_earlier_one_and_reaches_the_ai_as_empty(tmp_path):
    install_menu(tmp_path, "Reason8", REPO_MENU.read_text())
    given = ["general_retreat_cut=0.80", "army_control=general", "general_retreat_cut="]
    options = parse_options(given, engine_dir=tmp_path, ai="Reason8")
    assert options["general_retreat_cut"] == ""
    assert ai_options(options) == (
        " [OPTIONS] { log_inputs=on; general_retreat_cut=; army_control=general; }"
    )


def test_an_explicit_empty_option_is_not_left_to_the_menus_default():
    # the engine fills in the default, 0.50, only for an option missing from the script
    assert ai_options({"general_retreat_cut": ""}) == " [OPTIONS] { general_retreat_cut=; }"
    assert ai_options({}) == ""


def test_options_are_checked_against_the_installation_a_game_plays(tmp_path):
    development = MENU.replace("'fast'", "'faster'").replace("branch_only", "in_development")
    install_menu(tmp_path, "BARb", MENU, version="stable")
    install_menu(tmp_path, "BARb", development, version="dev")
    assert parse_options(["mode=fast"], engine_dir=tmp_path, ai="BARb")["mode"] == "fast"
    for option in ("mode=faster", "in_development=x"):
        with pytest.raises(SystemExit, match="one of fast, slow|has no option"):
            parse_options([option], engine_dir=tmp_path, ai="BARb")

    install_menu(tmp_path, "Reason8", MENU)
    install_menu(tmp_path, "Reason8", development, version="0.2")
    with pytest.raises(SystemExit, match="unique Reason8 installation"):
        parse_options(["mode=slow"], engine_dir=tmp_path, ai="Reason8")


def test_our_games_log_the_inputs_unless_told_otherwise(tmp_path):
    # also for an AI whose menu has no such option, as stock BARb's in an A/A test
    assert parse_options([], engine_dir=None, ai="BARb") == {"log_inputs": "on"}
    install_menu(tmp_path, "Reason8", REPO_MENU.read_text())
    options = parse_options(["log_inputs=off"], engine_dir=tmp_path, ai="Reason8")
    assert options == {"log_inputs": "off"}


def test_a_start_script_with_an_option_needs_the_engine_it_is_for(tmp_path, monkeypatch):
    monkeypatch.setattr("reason8.bot.game.team_game_layout", lambda *_: LAYOUT)
    install_menu(tmp_path / "engine", "Reason8", MENU)
    out = tmp_path / "script.txt"
    parser = argparse.ArgumentParser()
    add_arguments(parser)
    command = ["--map", "M", "--game", "G", "--out", str(out), "--ai-option", "mode=slow"]
    with pytest.raises(SystemExit, match="needs --engine-dir"):
        run(parser.parse_args(command))
    assert not out.exists()
    assert run(parser.parse_args([*command, "--engine-dir", str(tmp_path / "engine")])) == 0
    assert "mode=slow;" in out.read_text()


def test_computed_float_default_and_step_validation(tmp_path):
    computed_menu = (
        "return {\n"
        "  { key = 'gain', type = 'number', def = 0.1 + 0.2, min = 0, max = 1, step = 0.1 },\n"
        "}\n"
    )
    install_menu(tmp_path, "Reason8", computed_menu)
    assert parse_options(["gain=0.3"], engine_dir=tmp_path, ai="Reason8")["gain"] == "0.3"
    assert parse_options(["gain=0.4"], engine_dir=tmp_path, ai="Reason8")["gain"] == "0.4"
    with pytest.raises(SystemExit, match="expected a number"):
        parse_options(["gain=0.35"], engine_dir=tmp_path, ai="Reason8")


def test_malformed_ai_info_and_options_raise_lua_errors(tmp_path):
    from reason8.bot.installed_ais import ai_folders, parse_ai_info
    from reason8.lua import LuaSyntaxError

    with pytest.raises(LuaSyntaxError):
        menu_options("not valid lua {")
    with pytest.raises(ValueError, match="must be numeric"):
        menu_options("return { { key = 'cap', type = 'number', def = 'oops' } }")
    with pytest.raises(ValueError, match="duplicate AIOptions.lua option key 'cap'"):
        menu_options(
            "return { { key = 'cap', type = 'number' }, { key = 'cap', type = 'number' } }"
        )
    with pytest.raises(ValueError, match="entry 1 must be a table"):
        menu_options("return { 'not-a-table' }")

    with pytest.raises(ValueError, match=r"info\.lua:.*duplicate AIInfo\.lua key 'version'"):
        parse_ai_info(
            "return { { key = 'shortName', value = 'X' }, "
            "{ key = 'version', value = '1' }, { key = 'version', value = '2' } }",
            source="info.lua",
        )
    with pytest.raises(ValueError, match=r"info\.lua:.*no non-empty 'version'"):
        parse_ai_info(
            "return { { key = 'shortName', value = 'X' }, { key = 'version', value = '' } }",
            source="info.lua",
        )

    folder = tmp_path / "AI/Skirmish/Broken/0.1"
    folder.mkdir(parents=True)
    (folder / "AIInfo.lua").write_text("return { broken = ", encoding="utf-8")
    with pytest.raises(LuaSyntaxError, match=r"AIInfo\.lua"):
        ai_folders(tmp_path)
    (folder / "AIInfo.lua").write_bytes(b"\xff\xfe")
    with pytest.raises(LuaSyntaxError, match=r"AIInfo\.lua:.*invalid UTF-8 bytes"):
        ai_folders(tmp_path)


@pytest.mark.parametrize("value", ["0", "1", "true", "false"])
def test_bool_options_accept_recoil_boolean_strings(tmp_path, value):
    install_menu(tmp_path, "Reason8", REPO_MENU.read_text())
    options = parse_options([f"comm_merge={value}"], engine_dir=tmp_path, ai="Reason8")
    assert options["comm_merge"] == value


@pytest.mark.parametrize(
    ("option", "reason"),
    [
        ("comm_merge=", "only a text option can be empty"),
        ("comm_merge=yes", "one of 0, 1, false, true"),
        ("comm_merge=on", "one of 0, 1, false, true"),
        ("comm_merge=True", "one of 0, 1, false, true"),
        ("comm_merge=2", "one of 0, 1, false, true"),
    ],
)
def test_bool_options_reject_invalid_values(tmp_path, option, reason):
    install_menu(tmp_path, "Reason8", REPO_MENU.read_text())
    with pytest.raises(SystemExit, match=reason):
        parse_options([option], engine_dir=tmp_path, ai="Reason8")


def test_unknown_option_kind_is_rejected(tmp_path):
    weird_menu = "return { { key = 'shade', type = 'color', def = 'blue' } }\n"
    install_menu(tmp_path, "Reason8", weird_menu)
    with pytest.raises(SystemExit, match="unsupported option type 'color'"):
        parse_options(["shade=red"], engine_dir=tmp_path, ai="Reason8")


def test_invalid_number_field_error_names_option_key():
    with pytest.raises(ValueError, match="option 'cap' number field 'def' must be numeric"):
        menu_options("return { { key = 'cap', type = 'number', def = 'oops' } }")
