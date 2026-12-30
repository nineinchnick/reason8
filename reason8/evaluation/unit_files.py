"""The unit definitions the evaluation reports read.

`reason8.game.unitdefs` evaluates BAR unit files with sandboxed Lua 5.1 directly
(including Legion's long-string yard maps and numeric expressions), so evaluation
reports reuse `game_unit_defs` unchanged.
"""

from __future__ import annotations

from pathlib import Path

from reason8.game.unitdefs import UnitDef, game_unit_defs


def evaluation_unit_defs(data_dir: Path, game: str) -> dict[str, UnitDef]:
    """The unit definitions of an installed game version for evaluation reports."""
    return game_unit_defs(data_dir, game)
