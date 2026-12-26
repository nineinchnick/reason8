"""The Skirmish AIs installed under an engine, and which one of a name a game plays."""

from __future__ import annotations

import re
from pathlib import Path

SKIRMISH_AI_DIR = Path("AI") / "Skirmish"
AI_INFO_NAME = "AIInfo.lua"
_AI_FIELD = re.compile(
    r"""key\s*=\s*['"](shortName|version)['"]\s*,\s*value\s*=\s*['"]([^'"]+)['"]"""
)


def played_installation(engine_dir: Path, name: str) -> tuple[str, Path]:
    """The version and folder of the AI `name` that a game of ours plays in this engine."""
    matches = ai_folders(engine_dir).get(name, [])
    # The start script pins stock BARb to stable. Other names must be unambiguous.
    if name == "BARb":
        matches = [entry for entry in matches if entry[0] == "stable"]
    if len(matches) != 1:
        raise SystemExit(
            f"Cannot identify a unique {name} installation in {engine_dir}. "
            "Check --engine-dir and AIInfo.lua."
        )
    return matches[0]


def ai_folders(engine_dir: Path) -> dict[str, list[tuple[str, Path]]]:
    """Recoil discovers AIInfo.lua only at <short name>/<version>/ below Skirmish."""
    found: dict[str, list[tuple[str, Path]]] = {}
    for info_path in (engine_dir / SKIRMISH_AI_DIR).glob(f"*/*/{AI_INFO_NAME}"):
        if info_path.is_file():
            content = info_path.read_text(encoding="utf-8", errors="replace")
            info = dict(_AI_FIELD.findall(content))
            if "shortName" in info and "version" in info:
                found.setdefault(info["shortName"], []).append((info["version"], info_path.parent))
    return found
