"""The Skirmish AIs installed under an engine, and which one of a name a game plays."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from reason8.lua import decode_lua_bytes, load_lua_table

SKIRMISH_AI_DIR = Path("AI") / "Skirmish"
AI_INFO_NAME = "AIInfo.lua"
_IDENTITY_KEYS = ("shortName", "version")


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
    for info_path in sorted((engine_dir / SKIRMISH_AI_DIR).glob(f"*/*/{AI_INFO_NAME}")):
        if not info_path.is_file():
            continue
        source = str(info_path)
        content = decode_lua_bytes(info_path.read_bytes(), source=source)
        info = parse_ai_info(content, source=source)
        found.setdefault(info["shortName"], []).append((info["version"], info_path.parent))
    return found


def parse_ai_info(text: str, *, source: str | None = None) -> dict[str, str]:
    """Parse ``AIInfo.lua`` entries into a unique key-to-value map and validate identity."""
    entries = load_lua_table(text, source=source)
    if not isinstance(entries, list):
        raise ValueError(_with_source(source, "AIInfo.lua must return a list of field tables"))
    info: dict[str, str] = {}
    for index, entry in enumerate(entries, start=1):
        if not isinstance(entry, Mapping):
            raise ValueError(_with_source(source, f"AIInfo.lua entry {index} must be a table"))
        key = entry.get("key")
        if not isinstance(key, str) or not key:
            raise ValueError(
                _with_source(source, f"AIInfo.lua entry {index} key must be a non-empty string")
            )
        value = entry.get("value")
        if not isinstance(value, str):
            raise ValueError(
                _with_source(
                    source,
                    f"AIInfo.lua entry {index} ({key!r}) value must be a string, got {value!r}",
                )
            )
        if key in info:
            raise ValueError(_with_source(source, f"duplicate AIInfo.lua key {key!r}"))
        info[key] = value
    for required in _IDENTITY_KEYS:
        if not info.get(required):
            raise ValueError(_with_source(source, f"AIInfo.lua has no non-empty {required!r}"))
    return info


def _with_source(source: str | None, message: str) -> str:
    return f"{source}: {message}" if source else message
