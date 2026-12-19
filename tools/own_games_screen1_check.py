"""Checks before the games of Screen 1 of learning army targets are played
(`tools/own_games_screen1_jobs.sh`).

Usage::

    python3 tools/own_games_screen1_check.py option ENGINE_DIR KEY=VALUE
    uv run python tools/own_games_screen1_check.py smoke GAME_DIR KEY=VALUE

`KEY=VALUE` must be `DRAW_OPTION`, the only value of the option that draws and holds.
``option`` checks that the Reason8 AI installed in the engine copy `ENGINE_DIR` has the
option as a list of ``off``, its default, and ``draw``. Another AI's option of the same
name does not count. It uses only the standard library, so that a job can run it with the
host's Python.

``smoke`` checks one game of `reason8 eval games` played with the option: it ended well,
Reason8 played with it and the inputs logged, every team of Reason8 logged ``draw`` on
``general_models``, `missions.logged_missions` reads its event files, and every drawing
decision has the general's inputs of its team and ``moment``. A team without army units
never changes target, so never draws: the teams that drew nothing are counted, not
refused.

Both print what they found and exit with 3 when the check fails.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

AI_OPTIONS = "AI/Skirmish/Reason8/*/AIOptions.lua"
#: An option of ``AIOptions.lua``: a table one tab in, closed one tab in.
OPTION = re.compile(r"^\t\{\n(.*?)^\t\},?$", re.MULTILINE | re.DOTALL)
FIELD = re.compile(r"^\t\t(\w+) = '?([^',\n]*)'?,$", re.MULTILINE)
ITEM_KEY = re.compile(r"^\t\t\t\tkey = '([^']*)',$", re.MULTILINE)
#: The option that draws and holds, and its default, which does not.
DRAW_OPTION = "general_missions=draw"
DEFAULT = "off"
#: What a smoke game's event files must hold: the option in use, the draws, the ends of
#: holds and the inputs.
SMOKE_KINDS = ("general_models", "general_decision", "general_mission", "general_inputs")
LOGGED_INPUTS = ("log_inputs", "on")


class CheckFailed(Exception):
    pass


def main(arguments: list[str]) -> int:
    try:
        match arguments:
            case ["option", engine, setting]:
                print(check_option(Path(engine), setting))
            case ["smoke", game, setting]:
                print(check_smoke(Path(game), setting))
            case _:
                print(__doc__, file=sys.stderr)
                return 2
    except CheckFailed as error:
        print(error, file=sys.stderr)
        return 3
    return 0


def check_option(engine: Path, setting: str) -> str:
    """Whether the engine copy's Reason8 has the draw option; raises `CheckFailed` unless
    `setting` is `DRAW_OPTION` and Reason8 lists its value beside the default."""
    key, value = _draw_setting(setting)
    found = sorted(engine.glob(AI_OPTIONS))
    if len(found) != 1:
        raise CheckFailed(f"{engine} has {len(found)} Reason8 installations, not one")
    options = read_options(found[0].read_text(encoding="utf-8"))
    option = options.get(key)
    if option is None:
        raise CheckFailed(f"Reason8 of {found[0]} has no option {key!r}")
    fields = option["fields"]
    if fields.get("type") != "list" or fields.get("def") != DEFAULT:
        raise CheckFailed(f"{key} is no list option with the default {DEFAULT!r}")
    if not {DEFAULT, value} <= set(option["items"]):
        raise CheckFailed(f"{key} has no item {value!r}: {', '.join(option['items'])}")
    return f"{setting} draws with Reason8 of {found[0]}"


def _draw_setting(setting: str) -> tuple[str, str]:
    if setting != DRAW_OPTION:
        raise CheckFailed(f"the draw option is {DRAW_OPTION}, not {setting!r}")
    key, _, value = setting.partition("=")
    return key, value


def read_options(text: str) -> dict[str, dict]:
    """The options of an ``AIOptions.lua`` by key: their fields and list items' keys."""
    options = {}
    for block in OPTION.finditer(text):
        body = block.group(1)
        fields = dict(FIELD.findall(body))
        if "key" in fields:
            options[fields["key"]] = {"fields": fields, "items": ITEM_KEY.findall(body)}
    return options


def check_smoke(game: Path, setting: str) -> str:
    """What the smoke game logged; raises `CheckFailed` unless it ended well, Reason8
    played with `setting` (`DRAW_OPTION`) and logged inputs, each of its teams drew,
    `missions.logged_missions` reads the draws and releases, and each draw has the inputs
    of its team and ``moment``."""
    from reason8.army.own_games import missions  # the repository's, not the host's Python
    from reason8.bot import events

    key, value = _draw_setting(setting)
    try:
        result = json.loads((game / "result.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise CheckFailed(f"{game} has no readable result.json: {error}") from error
    if result.get("ok") is not True:
        raise CheckFailed(f"{game} did not end well")
    identity = result.get("identity") or {}
    played = dict(zip(identity.get("ais") or [], identity.get("options") or [], strict=False))
    options = played.get("Reason8") or {}
    for name, wanted in ((key, value), LOGGED_INPUTS):
        if options.get(name) != wanted:
            raise CheckFailed(f"{game}: Reason8 played with {name}={options.get(name)}")
    paths = events.event_files(game / "run")
    if not paths:
        raise CheckFailed(f"{game} has no event files")
    lines = missions.read_lines(paths, SMOKE_KINDS)
    counts = {kind: sum(line["kind"] == kind for line in lines) for kind in SMOKE_KINDS}
    missing = [kind for kind, count in counts.items() if not count]
    if missing:
        raise CheckFailed(f"{game} logs no {', '.join(missing)}: {counts}")
    try:
        found = missions.logged_missions(lines, last_frame=max(line["frame"] for line in lines))
    except ValueError as error:
        raise CheckFailed(f"{game}: {error}") from error
    teams = {team["team"] for team in result.get("teams") or [] if team.get("ai") == "Reason8"}
    drawing = {
        line["team"]
        for line in lines
        if line["kind"] == "general_models" and line.get("missions") == missions.DRAW
    }
    off = sorted(teams - drawing)
    if off:
        raise CheckFailed(f"{game}: teams {off} log no draw option")
    idle = sorted(teams - set(found.missions["team"].to_list()))
    inputs = {(line["team"], line["moment"]) for line in lines if line["kind"] == "general_inputs"}
    draws = [line for line in lines if line["kind"] == "general_decision" and "drawn" in line]
    for draw in draws:
        if (draw["team"], draw["moment"]) not in inputs:
            raise CheckFailed(
                f"{game}: team {draw['team']}'s draw at frame {draw['frame']} has no "
                f"general_inputs of moment {draw['moment']}"
            )
    return (
        f"{game}: {len(draws)} draws, {counts['general_mission']} holds ended, "
        f"{counts['general_inputs']} inputs logged, {found.missions.height} missions; "
        f"{len(idle)} of {len(teams)} teams drew nothing {idle}"
    )


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
