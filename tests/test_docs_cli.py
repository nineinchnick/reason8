"""The list of commands in the docs has every command of the ``reason8`` command line."""

import re
from itertools import pairwise

from reason8 import cli
from reason8.paths import REPO_ROOT

COMMANDS_DOC = REPO_ROOT / "docs" / "reference" / "commands.md"


def registered_commands() -> set[str]:
    commands = set()
    for name, *rest in cli.COMMANDS:
        if isinstance(rest[0], cli.CommandTarget):
            commands.add(name)
        else:
            commands |= {f"{name} {command[0]}" for command in rest[1]}
    return commands


def documented_commands(text: str) -> set[str]:
    """The commands named by the terms of the definition lists in `text`.

    A term names them in code spans, with their arguments or without: ``parse [PATH ...]``,
    ``maps fetch``. ``cloud up|down`` stands for both subcommands.
    """
    groups = {name for name, *rest in cli.COMMANDS if not isinstance(rest[0], cli.CommandTarget)}
    commands = set()
    for line, following in pairwise(text.splitlines()):
        if not following.startswith(": "):
            continue
        for span in re.findall(r"`([^`]+)`", line):
            name, *arguments = span.split()
            if name not in groups:
                commands.add(name)
            elif arguments:
                commands |= {f"{name} {subcommand}" for subcommand in arguments[0].split("|")}
    return commands


def test_documented_commands_reads_terms_only():
    text = (
        "`maps fetch`, `maps check`\n: Fetch. Not `maps other`.\n\n"
        "`parse [PATH ...]`\n: Parse.\n\n"
        "`cloud up|down`\n: Start or stop.\n\n"
        "Mentions `download` in a paragraph.\n"
    )
    assert documented_commands(text) == {
        "maps fetch",
        "maps check",
        "parse",
        "cloud up",
        "cloud down",
    }


def test_every_command_is_documented():
    documented = documented_commands(COMMANDS_DOC.read_text(encoding="utf-8"))
    assert sorted(registered_commands() - documented) == []


def test_no_removed_subcommand_is_documented():
    # top-level names are left out: terms that are no commands, such as options, look alike
    documented = documented_commands(COMMANDS_DOC.read_text(encoding="utf-8"))
    subcommands = {command for command in documented if " " in command}
    assert sorted(subcommands - registered_commands()) == []
