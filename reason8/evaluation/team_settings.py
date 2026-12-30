"""Whether every team of a benchmark game played with the settings the game asked for,
as the team's own log tells it."""

from __future__ import annotations

from bisect import bisect_right
from collections import Counter
from collections.abc import Mapping, Sequence

from reason8.bot import budget, events, general_retreat

#: The AI options a team's ``start`` record carries (``ai/native/Governor.cpp``).
REPORTED_OPTIONS = (
    "command_budget",
    "reaction_delays",
    "skill",
    "batch_cap",
    "army_control",
    "general_retreat",
    "general_retreat_cut",
    "general_explore",
    "team_pings",
    "share_builders",
    "log_inputs",
    "event_file",
)
#: The options only older libraries had and report.
LEGACY_OPTIONS = ("clamp_game_time",)
#: What a game asks for by not naming an option, where another value would lift a limit of
#: ADR 0004, leave the army to another commander or is not for play. Any other option
#: defaults to what the installed build says, and the teams only have to agree on it.
UNREQUESTED = {
    "command_budget": "defer",
    "reaction_delays": "on",
    "army_control": "general",  # a benchmark needs an installed general
    "general_explore": "off",
    "log_inputs": "off",
}
#: The values the library knows. It plays an unknown one as something else, an unknown
#: command budget as no budget at all.
KNOWN_VALUES = {
    "command_budget": budget.GOVERNOR_MODES,
    "reaction_delays": ("on", "off"),
    "army_control": ("barb", "threats", "general"),
    "clamp_game_time": ("on", "off"),
    "general_retreat": ("learned", "off"),
    "general_explore": ("off", "blocks"),
    "team_pings": ("on", "off"),
    "share_builders": ("on", "off"),
    "log_inputs": ("on", "off"),
    "event_file": ("on", "off"),
}
#: What the library plays when the option is empty or not there.
EMPTY_MEANS = {
    "clamp_game_time": "on",
    "general_retreat": "learned",
    "general_explore": "off",
    "team_pings": "on",
    "share_builders": "on",
    "event_file": "on",
}
#: The most orders of a batch without the option (``BATCH_CAP`` of
#: ``ai/native/NextOrder.cpp``), and with any.
BATCH_CAP = 16
#: The skill at which each reaction band after the first starts, as in the reaction tables
#: next to the library (``army_reactions.json``), and the band of a skill nobody knows.
BAND_STARTS = (10, 20, 30, 40)
UNKNOWN_SKILL_BAND = budget.DEFAULT_BAND
#: The kinds of line the check reads.
KINDS = (
    "start",
    "notice",
    "governor_mode",
    "army_control",
    "model",
    "general_models",
    "general_explore",
    "general_decision",
    # written once, so that a second one cannot hide the first
    "governor_minute",
    "governor_total",
    "control_totals",
    "general_times",
    "general_retreats",
    "worker_retreat_mode",
    "worker_retreat_totals",
    "decision_times",
)


def expected_options(identity: Mapping) -> dict[str, str]:
    """The options Reason8's teams have to start with in a game of this `identity`."""
    requested = identity["options"][identity["ais"].index("Reason8")]
    return {
        **UNREQUESTED,
        **{
            key: value
            for key, value in requested.items()
            if key in REPORTED_OPTIONS + LEGACY_OPTIONS
        },
    }


def check_teams(
    lines_by_team: Mapping[int, Sequence[dict]],
    expected: Mapping[str, str],
    *,
    general: Mapping,
) -> dict:
    """The settings the teams played with: their options, with what the library made of
    them where its log says. `general` is what the manifest of the installed general says
    of them: its ``retreat_cut`` and ``last_frame`` (``benchmark.installed_general``).

    Raise ValueError for the first team that did not play what `expected` asks for, or
    that played otherwise than another team.
    """
    played = {}
    for team, lines in sorted(lines_by_team.items()):
        try:
            played[team] = _team_settings(lines, expected, general)
        except ValueError as error:
            raise ValueError(f"team {team}: {error}") from error
    first, settings = next(iter(played.items()))
    for team, other in played.items():
        if keys := differing(settings, other):
            raise ValueError(f"teams {first} and {team} played with different {keys}")
    return settings


def differing(first: Mapping, second: Mapping) -> list[str]:
    """The settings two teams or games did not share."""
    return sorted(key for key in first.keys() | second.keys() if first.get(key) != second.get(key))


def _team_settings(lines: Sequence[dict], expected: Mapping[str, str], general: Mapping) -> dict:
    _check_once(lines)
    starts = _records(lines, "start")
    if len(starts) != 1:
        raise ValueError(f"{len(starts)} start records, not one")
    options = starts[0].get("options")
    if not isinstance(options, dict):
        raise ValueError("no options in the start record")
    _check_options(options, expected)
    governed = _budget_settings(lines, options)
    _check_controller(lines, options)
    policy = _policy_settings(lines, options)
    return (
        options
        | governed
        | policy
        | _army_settings(lines, options, policy)
        | _general_settings(lines, options, general)
    )


def _check_once(lines: Sequence[dict]) -> None:
    written = Counter(
        key for line in lines if (key := events.once_key(line["kind"], line)) is not None
    )
    for key, count in written.items():
        if count > 1:
            raise ValueError(f"{count} {' '.join(map(str, key))} records, not one")


def _check_options(options: Mapping, expected: Mapping[str, str]) -> None:
    for key, wanted in expected.items():
        if not events.same_value(options.get(key), wanted):
            raise ValueError(f"started with {key}={options.get(key)!r}, not {wanted!r}")
    for key, known in KNOWN_VALUES.items():
        if (value := _played(options, key)) not in known:
            raise ValueError(f"started with the unknown {key}={value!r}")


def _budget_settings(lines: Sequence[dict], options: Mapping) -> dict:
    records = _records(lines, "governor_mode")
    if len(records) != 1:
        raise ValueError(f"{len(records)} governor_mode records, not one")
    wanted = (options["command_budget"], budget.DEFAULT_BAND, budget.REVISION)
    governed = tuple(records[0].get(key) for key in ("mode", "band", "revision"))
    if governed != wanted or not events.is_whole(records[0]["revision"]):
        raise ValueError(f"governed by (mode, band, budget revision) {governed}, not {wanted}")
    return {"budget_band": budget.DEFAULT_BAND, "budget_revision": budget.REVISION}


def _check_controller(lines: Sequence[dict], options: Mapping) -> None:
    control = options["army_control"]
    modes = [record.get("mode") for record in _records(lines, "army_control")]
    if modes != (["general"] if control == "general" else []):
        raise ValueError(f"army_control records of {modes} with army_control={control}")
    if bool(_records(lines, "general_models")) != (control == "general"):
        raise ValueError(f"the general is loaded for army_control=general alone, not for {control}")
    models = len(_models(lines, "army"))
    if models != (1 if control == "threats" else 0):
        raise ValueError(f"{models} army model records with army_control={control}")


def _policy_settings(lines: Sequence[dict], options: Mapping) -> dict:
    """What the neural policy made of the options it reads."""
    codes = _notices(lines)
    notices = [code for code in codes if code in ("inputs_on", "inputs_off")]
    models = _models(lines, "policy")
    if "no_model" in codes:
        if (
            options["army_control"] != "general"
            or models
            or notices
            or _records(lines, "decision_times")
        ):
            raise ValueError("no_model notice disagrees with the builder policy")
        return {}
    if notices != [f"inputs_{options['log_inputs']}"]:
        raise ValueError(f"input logging notices {notices} with log_inputs={options['log_inputs']}")
    if len(models) != 1:
        raise ValueError(f"{len(models)} policy model records, not one")
    cap = models[0].get("batch_cap")
    asked_cap = options.get("batch_cap") or str(BATCH_CAP)
    if type(cap) is not int or not 1 <= cap <= BATCH_CAP or not events.same_value(cap, asked_cap):
        raise ValueError(f"batches of at most {cap!r} with batch_cap={asked_cap!r}")
    skill, source = models[0].get("skill"), models[0].get("skill_source")
    # a JSON true would compare as the skill 1
    if skill is not None and type(skill) not in (int, float):
        raise ValueError(f"skill {skill!r} is not a number")
    asked_skill = options.get("skill") or ""
    from_option = source == "the AI option skill"
    if from_option != bool(asked_skill) or (
        asked_skill and not events.same_value(skill, asked_skill)
    ):
        raise ValueError(f"skill {skill!r} from {source!r} with skill={asked_skill!r}")
    return {"batch_cap": cap, "skill": skill, "skill_source": source}


def _army_settings(lines: Sequence[dict], options: Mapping, policy: Mapping) -> dict:
    """The reaction delays of the army model's answers to threats, when it gives them."""
    if options["army_control"] != "threats":
        return {}
    delayed = options["reaction_delays"] == "on"
    if delayed and "no_reaction_delays" in _notices(lines):
        raise ValueError("the army model answers without reaction delays, with them asked for")
    band = _models(lines, "army")[0].get("reaction_band")
    if not delayed:
        bands = ("",)
    elif policy["skill_source"] == "not an input":
        bands = tuple(budget.BANDS)  # the model record does not say the skill
    elif policy["skill"] is None:
        bands = (UNKNOWN_SKILL_BAND,)
    else:
        bands = (list(budget.BANDS)[bisect_right(BAND_STARTS, policy["skill"])],)
    if band not in bands:
        raise ValueError(
            f"reaction delays of the band {band!r} for skill {policy['skill']} with "
            f"reaction_delays={options['reaction_delays']}"
        )
    return {"reaction_band": band}


def _general_settings(lines: Sequence[dict], options: Mapping, manifest: Mapping) -> dict:
    """What the general made of the options it reads."""
    general = options["army_control"] == "general"
    exploring = general and _played(options, "general_explore") == "blocks"
    modes = [record.get("mode") for record in _records(lines, "general_explore")]
    if modes != (["blocks"] if exploring else []):
        raise ValueError(
            f"general_explore records of {modes}, with exploration {'on' if exploring else 'off'}"
        )
    shifted = any("explore_block" in record for record in _records(lines, "general_decision"))
    if shifted and not exploring:
        raise ValueError("a decision was shifted by exploration that was not asked for")
    workers = _worker_settings(lines, options, manifest)
    if not general:
        return {}
    records = _records(lines, "general_models")
    if len(records) != 1:
        raise ValueError(f"{len(records)} general_models records, not one")
    record = records[0]
    if record.get("log_inputs") is not (options["log_inputs"] == "on"):
        raise ValueError(f"logged log_inputs={record.get('log_inputs')!r}")
    return (
        workers
        | _clock_settings(record, options, manifest)
        | _retreat_settings(record, options, manifest.get("retreat_cut"))
    )


def _worker_settings(lines: Sequence[dict], options: Mapping, manifest: Mapping) -> dict:
    modes = _records(lines, "worker_retreat_mode")
    totals = _records(lines, "worker_retreat_totals")
    notices = _notices(lines)
    expected_mode = manifest.get("worker_retreat_mode", "shadow")
    if "no_model" in notices and (
        expected_mode != "shadow" or "worker_retreat_cuts" not in manifest
    ):
        raise ValueError("no_model notice disagrees with the benchmark plan")
    if "worker_retreat_invalid" in notices:
        raise ValueError("invalid worker retreat bundle")
    if (
        options["army_control"] != "general"
        or _played(options, "general_retreat") != "learned"
        or (expected_mode == "shadow" and options["log_inputs"] != "on")
        or "worker_retreat_cuts" not in manifest
    ):
        if modes or totals:
            raise ValueError("unexpected worker retreat records")
        return {}
    if (
        len(modes) != 1
        or len(totals) != 1
        or not events.is_whole(totals[0].get("rated"))
        or totals[0]["rated"] < 0
    ):
        raise ValueError("missing or invalid worker retreat mode or totals")
    cuts = manifest["worker_retreat_cuts"]
    if not general_retreat.valid_cuts(cuts):
        raise ValueError("invalid worker retreat cuts in benchmark plan")
    actual = general_retreat.worker_cuts(modes[0].get("mode"), modes[0].get("cuts"), cuts)
    mode = modes[0]["mode"]
    if mode != expected_mode:
        raise ValueError(f"worker retreat mode {mode} differs from benchmark plan")
    return {"worker_retreat_mode": mode, "worker_retreat_cuts": actual}


def _clock_settings(record: Mapping, options: Mapping, manifest: Mapping) -> dict:
    """Whether the general of an older library clamps the game time, as its option and its
    manifest ask. One trained on whole games (no ``last_frame``) reads the time as it is
    whatever the option. Newer libraries play only such generals and log neither."""
    if "clamp_game_time" not in options and "clamp_game_time" not in record:
        if manifest.get("last_frame") is not None:
            raise ValueError(
                f"the manifest's last_frame {manifest['last_frame']!r} is of a general trained "
                "on part of the game, which a library without clamp_game_time does not play"
            )
        return {}
    asked = _played(options, "clamp_game_time") == "on"
    if asked and "last_frame" not in manifest:
        raise ValueError(
            "the benchmark plan records no last_frame of the general's manifest, so the "
            "clock played cannot be checked"
        )
    clamps = record.get("clamp_game_time")
    if clamps is not (asked and manifest["last_frame"] is not None):
        raise ValueError(
            f"the general clamps the game time: {clamps!r}, with "
            f"clamp_game_time={options.get('clamp_game_time')!r} and the manifest's "
            f"last_frame {manifest.get('last_frame')!r}"
        )
    return {"clamp_game_time": "on" if clamps else "off"}


def _retreat_settings(record: Mapping, options: Mapping, manifest_cut: float | None) -> dict:
    retreat = _played(options, "general_retreat")
    asked = options.get("general_retreat_cut") or ""
    if retreat != "off" and not asked and not general_retreat.is_cut(manifest_cut):
        raise ValueError(
            f"the benchmark plan records no retreat cut of the manifest ({manifest_cut!r}), "
            "so the cut played cannot be checked"
        )
    cut, source = record.get("retreat_cut"), record.get("retreat_cut_source")
    problem = general_retreat.cut_problem(
        cut, source, retreat=retreat, asked=asked, manifest_cut=manifest_cut
    )
    if problem:
        raise ValueError(problem)
    return {
        "general_retreat": retreat,
        "general_retreat_cut": cut,
        "general_retreat_cut_source": source,
    }


def _records(lines: Sequence[dict], kind: str) -> list[dict]:
    return [line for line in lines if line["kind"] == kind]


def _models(lines: Sequence[dict], role: str) -> list[dict]:
    return [record for record in _records(lines, "model") if record.get("role") == role]


def _notices(lines: Sequence[dict]) -> list[str]:
    return [record.get("code") for record in _records(lines, "notice")]


def _played(options: Mapping, key: str) -> str | None:
    return options.get(key) or EMPTY_MEANS.get(key)
