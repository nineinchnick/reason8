"""Tests for the ``reason8`` command line: every command is there and parses its flags."""

import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pytest

from reason8 import cli


def command_lines() -> list[list[str]]:
    lines = []
    for name, *rest in cli.COMMANDS:
        if isinstance(rest[0], str):
            lines += [[name, command[0]] for command in rest[1]]
        else:
            lines.append([name])
    return lines


@pytest.mark.parametrize("command", command_lines(), ids=" ".join)
def test_every_command_has_help(command, capsys):
    with pytest.raises(SystemExit) as exit_info:
        cli.make_parser().parse_args([*command, "--help"])
    assert exit_info.value.code == 0
    assert "usage: reason8 " + " ".join(command) in capsys.readouterr().out


def test_download_flags():
    args = cli.make_parser().parse_args(
        ["download", "--limit", "3", "--since", "2026-05-23", "--until", "2026-11-22", "--dry-run"]
    )
    assert args.limit == 3 and args.dry_run
    assert (args.since, args.until) == (datetime(2026, 5, 23), datetime(2026, 11, 22))


def test_sync_flags():
    args = cli.make_parser().parse_args(["sync", "pull", "replays", "tables", "--dry-run"])
    assert args.direction == "pull" and args.areas == ["replays", "tables"] and args.dry_run


def test_parse_flags():
    args = cli.make_parser().parse_args(
        ["parse", "a.sdfz", "replays", "--jobs", "4", "--force", "--out", "tables"]
    )
    assert args.inputs == [Path("a.sdfz"), Path("replays")]
    assert (args.jobs, args.force, args.out) == (4, True, Path("tables"))


def test_headless_tables_runs_the_state_tables():
    parser = cli.make_parser()
    assert parser.parse_args(["headless", "tables"]).run.__module__ == "reason8.headless.tables"


@pytest.mark.parametrize("argv", [["--help"], ["eval", "--help"], ["headless", "run", "--help"]])
def test_cli_does_not_eagerly_import_heavy_dependencies(argv):
    code = (
        "import sys\n"
        "from reason8 import cli\n"
        "try:\n"
        f"    cli.main({argv!r})\n"
        "except SystemExit:\n"
        "    pass\n"
        "heavy = [\n"
        "    name for name in ('torch', 'duckdb', 'xgboost', 'boto3') if name in sys.modules\n"
        "]\n"
        "assert not heavy, f'unexpectedly imported: {heavy}'\n"
    )
    completed = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr
