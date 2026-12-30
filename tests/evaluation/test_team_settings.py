"""Whether each team's log says it played with the settings its game asked for."""

import json
import math
import re

import pytest

from reason8 import paths
from reason8.bot import budget, build
from reason8.evaluation import team_settings

#: The options a build with a general starts a team with when a game asks for nothing.
STARTED = {
    "command_budget": "defer",
    "reaction_delays": "on",
    "skill": "",
    "batch_cap": "16.000000",
    "army_control": "general",
    "general_retreat": "learned",
    "general_retreat_cut": "0.50",
    "general_explore": "off",
    "team_pings": "on",
    "share_builders": "on",
    "log_inputs": "off",
    "event_file": "on",
}
MANIFEST_CUT = 0.8
#: What the manifest of a general trained on whole games says of it.
WHOLE_GAMES = {"retreat_cut": MANIFEST_CUT, "last_frame": None}
#: And of one trained on the first 18 minutes, whose clock an older library clamps.
EARLY_GAME = WHOLE_GAMES | {"last_frame": 18 * 60 * 30}


def expected(**requested):
    identity = {"ais": ["BARb", "Reason8"], "options": [{}, requested]}
    return team_settings.expected_options(identity)


def check(logs, asked=None, *, general=WHOLE_GAMES):
    return team_settings.check_teams(logs, asked or expected(), general=general)


def team_log(team=0, **started):
    """What the library logs for a team that starts with these options and keeps to them."""
    options = STARTED | started
    delayed = options["reaction_delays"] == "on"
    records = [
        {"kind": "start", "options": options},
        {
            "kind": "governor_mode",
            "mode": options["command_budget"],
            "band": "30-40",
            "revision": 2,
        },
        {"kind": "notice", "code": f"inputs_{options['log_inputs']}"},
        {
            "kind": "model",
            "role": "policy",
            "sha256": "f" * 64,
            "batch_cap": int(float(options["batch_cap"] or 16)),
            "skill": float(options["skill"] or 45.5),
            "skill_source": "the AI option skill"
            if options["skill"]
            else "the 0.9 quantile of training",
        },
    ]
    if options["army_control"] == "general":
        records.append({"kind": "army_control", "mode": "general"})
    if options["army_control"] == "threats":
        if not delayed:
            records.append({"kind": "notice", "code": "no_reaction_delays"})
        skill = float(options["skill"] or 45.5)
        band = "40 and up" if skill >= 40 else "20-30"
        records.append({"kind": "model", "role": "army", "reaction_band": band if delayed else ""})
    if options["army_control"] == "general":
        learned = options["general_retreat"] != "off"
        cut = options["general_retreat_cut"]
        models = {
            "kind": "general_models",
            "general_sha256": "1" * 64,
            "manifest_sha256": "4" * 64,
            "log_inputs": options["log_inputs"] == "on",
            "retreat_cut": float(cut or MANIFEST_CUT) if learned else 0.0,
            "retreat_cut_source": ("option" if cut else "manifest") if learned else "off",
        }
        if "clamp_game_time" in options:  # an older library, whose general saw whole games
            models["clamp_game_time"] = False
        records.append(models)
        if options["general_explore"] == "blocks":
            records.append({"kind": "general_explore", "mode": "blocks"})
    return [{**record, "team": team} for record in records]


def changed(kind, *, role=None, **fields):
    """A team's log with other `fields` in its record of `kind` (and `role`)."""
    return [
        record | fields if record["kind"] == kind and record.get("role") == role else record
        for record in team_log()
    ]


def without(kind):
    return [record for record in team_log() if record["kind"] != kind]


def threats(**changes):
    log = team_log(army_control="threats")
    return [record | changes if record.get("role") == "army" else record for record in log]


@pytest.mark.parametrize(
    "requested",
    [
        {},
        {"command_budget": "off"},
        {"command_budget": "count", "reaction_delays": "off"},
        {"army_control": "barb"},
        {"army_control": "threats"},
        {"army_control": "threats", "reaction_delays": "off"},
        {"army_control": "threats", "skill": "25"},
        {"skill": "30"},
        {"batch_cap": "1"},
        {"general_retreat": "off"},
        {"general_retreat_cut": "0.8"},
        {"general_retreat_cut": ""},
        {"general_explore": "blocks"},
        {"log_inputs": "on"},
        {"team_pings": "off"},
        {"share_builders": "off"},
        {"team_pings": "", "share_builders": "", "event_file": ""},
        {"disabledunits": "armpw"},  # not an option the library reports
    ],
)
def test_teams_that_played_what_was_asked_pass(requested):
    started = {key: value for key, value in requested.items() if key in STARTED}
    logs = {team: team_log(team, **started) for team in (0, 1)}
    check(logs, expected(**requested))


def test_the_settings_are_the_ones_the_library_made_of_the_options():
    assert check({0: team_log()}) == STARTED | {
        "batch_cap": 16,
        "skill": 45.5,
        "skill_source": "the 0.9 quantile of training",
        "general_retreat_cut": 0.5,
        "general_retreat_cut_source": "option",
        "budget_band": "30-40",
        "budget_revision": 2,
    }


@pytest.mark.parametrize(
    ("requested", "started", "problem"),
    [
        ({}, {"command_budget": "off"}, "command_budget='off', not 'defer'"),
        ({"command_budget": "defer"}, {"command_budget": "off"}, "command_budget='off'"),
        ({}, {"reaction_delays": "off"}, "reaction_delays='off', not 'on'"),
        ({}, {"general_explore": "blocks"}, "general_explore='blocks', not 'off'"),
        ({}, {"log_inputs": "on"}, "log_inputs='on', not 'off'"),
        ({}, {"army_control": "barb"}, "army_control='barb', not 'general'"),
        ({"batch_cap": "1"}, {}, "batch_cap='16.000000', not '1'"),
        ({"command_budget": "maybe"}, {"command_budget": "maybe"}, "unknown command_budget"),
        ({"army_control": "player"}, {"army_control": "player"}, "unknown army_control"),
        ({"general_retreat": "of"}, {"general_retreat": "of"}, "unknown general_retreat"),
        ({"clamp_game_time": "no"}, {"clamp_game_time": "no"}, "unknown clamp_game_time"),
        ({"team_pings": "of"}, {"team_pings": "of"}, "unknown team_pings"),
        ({"share_builders": "of"}, {"share_builders": "of"}, "unknown share_builders"),
        ({"event_file": "of"}, {"event_file": "of"}, "unknown event_file"),
    ],
)
def test_teams_that_all_started_otherwise_are_refused(requested, started, problem):
    logs = {team: team_log(team, **started) for team in (0, 1)}
    with pytest.raises(ValueError, match=f"team 0: started with .*{problem}"):
        check(logs, expected(**requested))


@pytest.mark.parametrize(
    ("log", "problem"),
    [
        ([], "0 start records"),
        (without("governor_mode"), "0 governor_mode records"),
        (team_log() + [{"kind": "governor_mode", "mode": "off"}], "2 governor_mode records"),
        (changed("governor_mode", mode="off"), r"governed by .*'off'"),
        (changed("governor_mode", band="40 and up"), "40 and up"),
        (changed("governor_mode", revision=1), "30-40', 1"),
        (changed("governor_mode", revision=2.0), "30-40', 2.0"),
        (without("army_control"), r"army_control records of \[\]"),
        (changed("army_control", mode="player"), r"army_control records of \['player'\]"),
        (without("general_models"), "the general is loaded for army_control=general alone"),
        (team_log() + [{"kind": "model", "role": "army"}], "1 army model records with"),
        (without("notice"), r"input logging notices \[\] with log_inputs=off"),
        (changed("notice", code="inputs_on"), r"notices \['inputs_on'\] with log_inputs=off"),
        (without("model"), "0 policy model records"),
        (changed("model", role="policy", batch_cap=1), "batches of at most 1 with"),
        (changed("model", role="policy", batch_cap=None), "batches of at most None"),
        (
            changed("model", role="policy", skill=20.0, skill_source="the AI option skill"),
            "skill 20.0 from 'the AI option skill' with skill=''",
        ),
        (changed("model", role="policy", skill=True), "skill True is not a number"),
        (team_log() + [{"kind": "general_explore", "mode": "blocks"}], "exploration off"),
        (team_log() + [{"kind": "general_decision", "explore_block": 0}], "not asked for"),
        (team_log() + [team_log()[-1]], "2 general_models records"),
        (changed("general_models", log_inputs=True), "logged log_inputs=True"),
        (changed("general_models", retreat_cut=0.8), "retreat cut 0.8 from 'option'"),
        (changed("general_models", retreat_cut=True), "retreat cut True"),
        (changed("general_models", retreat_cut=math.nan), "retreat cut nan"),
        (changed("general_models", retreat_cut=1.5), "retreat cut 1.5"),
        (changed("general_models", retreat_cut_source="manifest"), "from 'manifest'"),
        (
            changed("general_models", retreat_cut=0.0, retreat_cut_source="off"),
            "0.0 from 'off', with general_retreat=learned",
        ),
    ],
)
def test_one_team_that_played_otherwise_than_it_started_is_refused(log, problem):
    logs = {0: team_log(0), 1: log}
    with pytest.raises(ValueError, match=f"team 1: .*{problem}"):
        check(logs)


@pytest.mark.parametrize(
    ("log", "problem"),
    [
        (
            team_log(army_control="threats") + [{"kind": "notice", "code": "no_reaction_delays"}],
            "without reaction delays, with them asked for",
        ),
        (threats(reaction_band=""), "band '' for skill 45.5 with reaction_delays=on"),
        (threats(reaction_band="30-40"), "band '30-40' for skill 45.5"),
        (threats(reaction_band=None), "band None"),
    ],
)
def test_an_army_model_that_answers_without_its_delays_is_refused(log, problem):
    with pytest.raises(ValueError, match=f"team 0: .*{problem}"):
        check({0: log}, expected(army_control="threats"))


@pytest.mark.parametrize("reaction_band", ["40 and up", "", None])
def test_a_second_army_model_record_is_refused(reaction_band):
    log = threats()
    log.append({"kind": "model", "role": "army", "reaction_band": reaction_band})
    with pytest.raises(ValueError, match="team 0: 2 army model records"):
        check({0: log}, expected(army_control="threats"))


def minute(number, **fields):
    return {"kind": "governor_minute", "minute": number, "seen": 5} | fields


@pytest.mark.parametrize(
    ("records", "problem"),
    [
        ([{"kind": "governor_total"}] * 2, "2 governor_total records"),
        ([minute(1), minute(2), minute(2, seen=0)], "2 governor_minute 2 records"),
        ([{"kind": "control_totals", "left": 3}, {"kind": "control_totals"}], "2 control_totals"),
        ([{"kind": "decision_times", "final": True}] * 2, "2 decision_times records"),
        ([{"kind": "general_times"}] * 2, "2 general_times records"),
        ([{"kind": "general_retreats"}] * 2, "2 general_retreats records"),
    ],
)
def test_a_record_that_could_hide_an_earlier_one_is_refused(records, problem):
    with pytest.raises(ValueError, match=f"team 0: {problem}.*not one"):
        check({0: team_log() + records})


def test_a_team_writes_other_records_again_and_again():
    records = [minute(1), minute(2), {"kind": "decision_times", "final": False}]
    records += [
        {"kind": "decision_times", "final": False},
        {"kind": "decision_times", "final": True},
        {"kind": "governor_total"},
        {"kind": "control_totals"},
    ]
    check({0: team_log() + records})


def test_delays_that_were_turned_off_must_be_gone():
    asked = expected(army_control="threats", reaction_delays="off")
    log = team_log(army_control="threats", reaction_delays="off")
    log = [
        record | {"reaction_band": "40 and up"} if "reaction_band" in record else record
        for record in log
    ]
    with pytest.raises(ValueError, match="band '40 and up' for skill 45.5 with .*=off"):
        check({0: log}, asked)


@pytest.mark.parametrize(
    ("skill_fields", "band"),
    [
        ({"skill": None, "skill_source": "missing"}, "30-40"),
        ({"skill": None, "skill_source": "not an input"}, "10-20"),  # not in the record
    ],
)
def test_the_delays_of_a_model_that_logs_no_skill(skill_fields, band):
    log = [
        record | skill_fields if record.get("role") == "policy" else record
        for record in threats(reaction_band=band)
    ]
    check({0: log}, expected(army_control="threats"))


@pytest.mark.parametrize(("asked", "cap"), [("abc", 1), ("20", 16), ("1.5", 1), ("0", 1)])
def test_a_batch_cap_the_library_cannot_keep_is_refused(asked, cap):
    log = team_log(batch_cap="16")
    log[0]["options"]["batch_cap"] = asked
    log = [record | {"batch_cap": cap} if "batch_cap" in record else record for record in log]
    with pytest.raises(ValueError, match=f"batches of at most {cap} with batch_cap='{asked}'"):
        check({0: log}, expected(batch_cap=asked))


def test_a_true_does_not_pass_as_the_skill_1():
    log = [
        record | {"skill": True} if record.get("role") == "policy" else record
        for record in team_log(skill="1")
    ]
    with pytest.raises(ValueError, match="skill True is not a number"):
        check({0: log}, expected(skill="1"))


def test_a_skill_the_model_does_not_read_is_refused():
    log = [
        record | {"skill": None, "skill_source": "not an input"}
        if record.get("role") == "policy"
        else record
        for record in team_log(skill="30")
    ]
    with pytest.raises(ValueError, match="skill None from 'not an input' with skill='30'"):
        check({0: log}, expected(skill="30"))


@pytest.mark.parametrize(
    ("asked", "general", "clamps"),
    [
        ("on", WHOLE_GAMES, False),
        ("on", EARLY_GAME, True),
        ("off", WHOLE_GAMES, False),
        ("off", EARLY_GAME, False),
        ("off", {"retreat_cut": MANIFEST_CUT}, False),  # off needs no manifest
    ],
)
def test_the_clock_an_older_library_was_asked_for_passes(asked, general, clamps):
    log = changed("general_models", clamp_game_time=clamps)
    log[0]["options"] = STARTED | {"clamp_game_time": asked}
    settings = check({0: log}, expected(clamp_game_time=asked), general=general)
    assert settings["clamp_game_time"] == ("on" if clamps else "off")


@pytest.mark.parametrize(
    ("asked", "general", "clamps", "problem"),
    [
        ("on", WHOLE_GAMES, True, "clamps the game time: True.*last_frame None"),
        ("on", EARLY_GAME, False, "clamps the game time: False.*last_frame 32400"),
        ("off", EARLY_GAME, True, "clamps the game time: True.*clamp_game_time='off'"),
        ("on", WHOLE_GAMES, None, "clamps the game time: None"),
        ("on", {"retreat_cut": MANIFEST_CUT}, False, "records no last_frame"),
    ],
)
def test_a_clock_an_older_library_was_not_asked_for_is_refused(asked, general, clamps, problem):
    log = changed("general_models", clamp_game_time=clamps)
    log[0]["options"] = STARTED | {"clamp_game_time": asked}
    with pytest.raises(ValueError, match=f"team 0: .*{problem}"):
        check({0: log}, expected(clamp_game_time=asked), general=general)


@pytest.mark.parametrize(
    ("manifest_cut", "problem"),
    [
        (MANIFEST_CUT, "retreat cut 0.6 from 'manifest'.*the manifest's 0.8"),
        (None, r"no retreat cut of the manifest \(None\)"),
        (True, r"no retreat cut of the manifest \(True\)"),
        (1.2, r"no retreat cut of the manifest \(1.2\)"),
    ],
)
def test_a_cut_all_teams_took_wrong_from_the_manifest_is_refused(manifest_cut, problem):
    log = team_log(general_retreat_cut="")
    log[-1]["retreat_cut"] = 0.6
    logs = {team: [record | {"team": team} for record in log] for team in (0, 1)}
    general = WHOLE_GAMES | {"retreat_cut": manifest_cut}
    with pytest.raises(ValueError, match=f"team 0: .*{problem}"):
        check(logs, expected(general_retreat_cut=""), general=general)


@pytest.mark.parametrize(
    ("other", "key"),
    [
        (team_log(1, batch_cap="1.000000"), "batch_cap"),
        (team_log(1, share_builders="off"), "share_builders"),
        (team_log(1, general_retreat_cut=""), "general_retreat_cut"),
        (changed("model", role="policy", skill=20.0), "skill"),
    ],
)
def test_teams_have_to_agree_on_what_no_game_asked_for(other, key):
    logs = {0: team_log(0), 1: other}
    with pytest.raises(ValueError, match=f"teams 0 and 1 played with different .*'{key}'"):
        check(logs)


def test_the_reported_options_are_the_ones_the_library_logs():
    source = (paths.REPO_ROOT / "ai" / "native" / "Governor.cpp").read_text(encoding="utf-8")
    listed = re.search(r"for \(const char\* key : \{(.*?)\}\)", source, re.DOTALL)[1]
    assert team_settings.REPORTED_OPTIONS == tuple(re.findall(r'"(\w+)"', listed))


def test_an_unasked_option_is_expected_at_the_default_of_a_build_with_a_general():
    source = (paths.REPO_ROOT / "ai" / "Reason8" / "AIOptions.lua").read_text(encoding="utf-8")
    menu = build.ai_options(source, limits_only=False, holds_general=True, holds_retreat=True)
    defaults = dict(re.findall(r"key = '(\w+)',[^{}]*?\bdef = '([^']*)'", menu))
    assert team_settings.UNREQUESTED == {key: defaults[key] for key in team_settings.UNREQUESTED}


def test_the_reaction_bands_are_the_ones_of_the_reaction_table():
    table = json.loads((paths.REPO_ROOT / "ai" / "Reason8" / "army_reactions.json").read_text())
    for bands in table["reactions"].values():
        assert list(bands) == list(budget.BANDS)
        assert tuple(band["low"] for band in bands.values())[1:] == team_settings.BAND_STARTS


def test_every_team_must_log_the_installed_worker_cuts_only_in_shadow():
    cuts = {"ground": 0.4}
    general = WHOLE_GAMES | {"worker_retreat_cuts": cuts}
    mode = {"kind": "worker_retreat_mode", "mode": "shadow", "cuts": cuts}
    total = {"kind": "worker_retreat_totals", "rated": 0}
    logs = {team: [*team_log(team, log_inputs="on"), mode, total] for team in (0, 1)}
    asked = expected(log_inputs="on")
    settings = check(logs, asked, general=general)
    assert settings["worker_retreat_cuts"] == cuts and settings["general_retreat_cut"] == 0.5
    for bad in ([], [mode], [mode | {"cuts": {"ground": True}}, total], [mode, mode, total]):
        with pytest.raises(ValueError, match="team 1"):
            check(logs | {1: [*team_log(1, log_inputs="on"), *bad]}, asked, general=general)
    assert "worker_retreat_mode" not in check({0: team_log()}, general=general)
    with pytest.raises(ValueError, match="unexpected worker"):
        check({0: [*team_log(), mode]}, general=general)


@pytest.mark.parametrize("logging", ["off", "on"])
def test_worker_benchmarks_need_live_control_even_without_inputs(logging):
    cuts = {"commander": 0.15}
    general = WHOLE_GAMES | {"worker_retreat_mode": "live", "worker_retreat_cuts": cuts}
    mode = {"kind": "worker_retreat_mode", "mode": "live", "cuts": cuts}
    totals = {"kind": "worker_retreat_totals", "rated": 2}
    asked = expected(log_inputs=logging)
    lines = team_log(log_inputs=logging)
    result = check({0: [*lines, mode, totals]}, asked, general=general)
    assert result["worker_retreat_mode"] == "live"
    with pytest.raises(ValueError, match="worker retreat mode"):
        check({0: [*lines, mode | {"mode": "shadow"}, totals]}, asked, general=general)


def test_a_policy_load_failure_cannot_turn_a_live_benchmark_into_shadow():
    general = WHOLE_GAMES | {"worker_retreat_mode": "live", "worker_retreat_cuts": {"ground": 0.4}}
    absent = {"kind": "notice", "code": "no_model"}
    lines = [line for line in team_log() if line["kind"] not in ("model", "notice")]
    with pytest.raises(ValueError, match="no_model notice disagrees with the benchmark plan"):
        check({0: [*lines, absent]}, general=general)
    with pytest.raises(ValueError, match="no_model notice disagrees with the builder policy"):
        check({0: [*team_log(), absent]}, general=general)
