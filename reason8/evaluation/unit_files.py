"""The unit definitions the evaluation reports read.

`reason8.game.unitdefs` takes only plain Lua literals. It skips Legion's vehicle plants
(``legvp``, ``legavp``), whose yard map is a long string (``[[...]]``), and its energy
converter (``legeconv``), whose efficiency is written ``1 / 70``. The training tables are made
with those three missing. Reading them there would add Legion's vehicle plants to the builders
the models learn from, so the reports read them here instead.
"""

from __future__ import annotations

import re
from pathlib import Path

from reason8.game.package import find_game_package, read_package
from reason8.game.unitdefs import UNITS_PREFIX, UnitDef, read_unit_defs

_NUMBER = r"\d+(?:\.\d+)?"
#: Comments and quoted strings come first, so that nothing inside them is rewritten.
_BEYOND_LITERALS = re.compile(
    rf"""
    --\[(?P<comment>=*)\[.*?\](?P=comment)\] | --[^\n]*
    | "(?:\\.|[^"\\])*" | '(?:\\.|[^'\\])*'
    | \[(?P<level>=*)\[\n?(?P<long_string>.*?)\](?P=level)\]
    | (?<==)\s*(?P<left>{_NUMBER})\s*/\s*(?P<right>{_NUMBER})(?=\s*[,;}}])
    """,
    re.VERBOSE | re.DOTALL,
)


def evaluation_unit_defs(data_dir: Path, game: str) -> dict[str, UnitDef]:
    """`unitdefs.game_unit_defs` of an installed game version, with the units it skips for a
    long string or a division. A unit it does read keeps the definition it gives."""
    files = read_package(data_dir, find_game_package(data_dir, game), UNITS_PREFIX)
    rewritten = {}
    for path, content in files.items():
        text = content.decode("utf-8", errors="replace")
        plain_text = as_plain_literals(text)
        if plain_text != text:
            rewritten[path] = plain_text.encode()
    return read_unit_defs(rewritten) | read_unit_defs(files)


def as_plain_literals(text: str) -> str:
    """A unit file with its long strings quoted and its divisions of two numbers worked out."""
    return _BEYOND_LITERALS.sub(_plain_literal, text)


def _plain_literal(match: re.Match[str]) -> str:
    long_string = match["long_string"]
    if long_string is not None:
        escaped = long_string.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped}"'
    if match["left"] is not None and float(match["right"]) != 0:
        return f" {float(match['left']) / float(match['right'])!r}"
    return match[0]
