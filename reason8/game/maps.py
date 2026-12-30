"""BAR's map metadata: recommended start positions and default start boxes per map.

Usage::

    uv run reason8 maps fetch     # fetch the pinned map list into the data dir

BAR keeps a list of its maps in the `maps-metadata` repository (``map_list.yaml``). For each
map it holds the start positions the game recommends, with a role each, for one or more
layouts (a number of teams and a team size), whether the game shows them by default, and
the default start boxes per number of teams. The lobby sends the same data to every game
in lobby options (``mapmetadata_startpos``, ``mapmetadata_startboxes_set``,
``mapmetadata_startbox_override``), so a replay records what its game used.

The list is not kept in this repository: it is fetched at a pinned commit into
``<data dir>/maps-metadata/`` and read from there, which keeps it current and every run
reproducible. See docs/decisions/0014-take-positions-from-the-map-metadata.md.
"""

from __future__ import annotations

import argparse
import base64
import binascii
import functools
import json
import math
import os
import zlib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import yaml

from reason8.data.download import make_client
from reason8.paths import data_dir

REPOSITORY = "beyond-all-reason/maps-metadata"
#: The commit of maps-metadata we read. Move it on purpose: recommended positions and
#: default boxes change (Supreme Isthmus got new default boxes in November 2026).
COMMIT = "7953bf6e00180061f65db8255a579453fc0870c1"
MAP_LIST_URL = f"https://raw.githubusercontent.com/{REPOSITORY}/{COMMIT}/map_list.yaml"
DIRECTORY = "maps-metadata"
#: Start boxes are drawn on a grid of this many units per map side.
BOX_GRID = 200

type Point = tuple[float, float]  # (x, z) in map units (elmos)


@dataclass(frozen=True, kw_only=True)
class SpawnPoint:
    """One recommended start position."""

    id: str  # the list's name for the point, e.g. "P2"
    x: float
    z: float
    role: str | None  # front, tech, air, sea, or two of them such as front/tech


@dataclass(frozen=True)
class Layout:
    """The recommended start positions for one number of teams and one team size."""

    team_count: int
    players_per_team: int
    sides: tuple[tuple[SpawnPoint, ...], ...]  # one tuple of spawn points per team


@dataclass(frozen=True)
class StartPositions:
    """The layouts of recommended start positions of one map."""

    layouts: tuple[Layout, ...]

    def layout_for(self, team_count: int, players_per_team: int) -> Layout | None:
        """The layout for a game of this shape, chosen as the game chooses it: exact match."""
        for layout in self.layouts:
            if layout.team_count == team_count and layout.players_per_team == players_per_team:
                return layout
        return None


#: A start box: the corner points of a polygon on the box grid, each with the strength of
#: the curve through it (None for a plain corner). Two points are the corners of a rectangle.
type Box = tuple[tuple[float, float, float | None], ...]


@dataclass(frozen=True)
class MapMetadata:
    """What the map list says about the starts of one map."""

    start_positions: StartPositions | None
    overlay_default: bool | None  # the game shows the recommended positions by default
    start_boxes: Mapping[int, tuple[Box, ...]]  # default boxes by number of teams


def parse_start_positions(document: Any) -> StartPositions | None:
    """Read ``startPos`` of the map list, or a decoded ``mapmetadata_startpos`` option."""
    if document is None:
        return None
    if not isinstance(document, Mapping):
        raise ValueError(f"start positions must be a mapping, got {type(document).__name__}")
    points = _optional_mapping(document.get("positions"), "start positions 'positions'")
    team_entries = _optional_list(document.get("team"), "start positions 'team'")
    layouts = [_parse_layout(entry, points) for entry in team_entries]
    return StartPositions(tuple(layouts)) if layouts else None


def parse_boxes(arrangement: Any) -> tuple[Box, ...] | None:
    """Read one arrangement of start boxes (``{"startboxes": [{"poly": [...]}, ...]}``)."""
    if arrangement is None:
        return None
    if not isinstance(arrangement, Mapping):
        raise ValueError(
            f"start box arrangement must be a mapping, got {type(arrangement).__name__}"
        )
    if "startboxes" not in arrangement:
        if not arrangement:
            return None
        raise ValueError("non-empty start box arrangement is missing 'startboxes'")
    raw_boxes = arrangement["startboxes"]
    if raw_boxes is None:
        return None
    if not isinstance(raw_boxes, list):
        raise ValueError(f"'startboxes' must be a list, got {type(raw_boxes).__name__}")
    if not raw_boxes:
        return None
    boxes = []
    for box in raw_boxes:
        if not isinstance(box, Mapping):
            raise ValueError(f"start box must be a mapping, got {type(box).__name__}")
        poly = box["poly"]
        if not isinstance(poly, list) or len(poly) < 2:
            raise ValueError("start box 'poly' must be a list of at least 2 points")
        corners = []
        for point in poly:
            if not isinstance(point, Mapping):
                raise ValueError(f"box point must be a mapping, got {type(point).__name__}")
            strength = point.get("strength")
            if strength is not None:
                strength = _require_number(strength, "strength")
            corners.append(
                (
                    _require_number(point["x"], "x"),
                    _require_number(point["y"], "y"),
                    strength,
                )
            )
        boxes.append(tuple(corners))
    return tuple(boxes)


def parse_box_sets(document: Any, *, opaque_keys: bool = False) -> dict[int, tuple[Box, ...]]:
    """Default boxes by number of teams, from the map list or the lobby option.

    The map list keys its arrangements by an opaque id (``opaque_keys=True``); the number of
    teams is always the number of boxes. The ``mapmetadata_startboxes_set`` option keys them
    by the number of teams (positive integer strings matching each arrangement's box count).
    """
    if document is None:
        return {}
    if not isinstance(document, Mapping):
        raise ValueError(f"start box sets must be a mapping, got {type(document).__name__}")
    found: dict[int, tuple[Box, ...]] = {}
    for key, arrangement in document.items():
        boxes = parse_boxes(arrangement)
        if opaque_keys:
            if boxes:
                found[len(boxes)] = boxes
            continue
        key_text = str(key)
        if not (key_text.isascii() and key_text.isdigit()) or int(key_text) <= 0:
            raise ValueError(f"start box set key must be a positive integer, got {key!r}")
        team_count = int(key_text)
        if not boxes:
            raise ValueError(f"start box set {key!r} has no start boxes")
        if team_count != len(boxes):
            raise ValueError(
                f"start box set {key!r} declares {team_count} teams, got {len(boxes)} boxes"
            )
        found[team_count] = boxes
    return found


def bounding_box(box: Box) -> tuple[float, float, float, float]:
    """(left, top, right, bottom) of a box, as fractions of the map."""
    xs = [point[0] / BOX_GRID for point in box]
    ys = [point[1] / BOX_GRID for point in box]
    return (min(xs), min(ys), max(xs), max(ys))


def decode_option(value: str | None) -> Any:
    """A lobby option in the game's ``base64url(zlib(json))`` format; None for explicit
    empty/off sentinels (``None``, ``""``, ``"0"``)."""
    if value is None or value in ("", "0"):
        return None
    try:
        padded = value + "=" * (-len(value) % 4)
        packed = base64.b64decode(padded, altchars=b"-_", validate=True)
        decompressor = zlib.decompressobj()
        raw = decompressor.decompress(packed) + decompressor.flush()
        if not decompressor.eof or decompressor.unused_data:
            raise ValueError("incomplete or trailing data in zlib payload")
        decoded = json.loads(raw.decode("utf-8"), parse_constant=_reject_json_constant)
    except (binascii.Error, zlib.error, ValueError, UnicodeDecodeError) as error:
        raise ValueError(f"invalid encoded lobby option: {error}") from error
    if decoded is None:
        raise ValueError("invalid encoded lobby option: JSON null is not a valid option")
    return decoded


def encode_option(document: Any) -> str:
    """The inverse of `decode_option`."""
    packed = zlib.compress(json.dumps(document, separators=(",", ":")).encode("utf-8"))
    return base64.urlsafe_b64encode(packed).decode("ascii").rstrip("=")


def map_list_path(directory: Path | None = None) -> Path:
    """Where the pinned map list is cached."""
    return (directory or data_dir() / DIRECTORY) / f"map_list-{COMMIT[:12]}.yaml"


def fetch_map_list(directory: Path | None = None, client: httpx.Client | None = None) -> Path:
    """Download the pinned map list unless it is already cached; return its path."""
    path = map_list_path(directory)
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(path.name + ".part")
    with client or make_client() as http:
        response = http.get(MAP_LIST_URL)
        response.raise_for_status()
        temporary_path.write_bytes(response.content)
    os.replace(temporary_path, path)
    return path


def parse_map_list(text: str) -> dict[str, MapMetadata]:
    """The start data of every map of a map list, by the map's engine name."""
    loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    document = yaml.load(text, Loader=loader)
    if document is None:
        return {}
    if not isinstance(document, Mapping):
        raise ValueError(f"map list must be a mapping, got {type(document).__name__}")
    maps = {}
    for map_key, entry in document.items():
        if not isinstance(entry, Mapping):
            raise ValueError(
                f"map list entry {map_key!r} must be a mapping, got {type(entry).__name__}"
            )
        name = entry.get("springName")
        if not isinstance(name, str) or not name:
            raise ValueError(f"map list entry {map_key!r} is missing a string springName")
        overlay_default = entry.get("startPosActive")
        if overlay_default is not None and not isinstance(overlay_default, bool):
            raise ValueError(
                f"map {name!r} startPosActive must be a bool or None, got {overlay_default!r}"
            )
        maps[name] = MapMetadata(
            start_positions=parse_start_positions(entry.get("startPos")),
            overlay_default=overlay_default,
            start_boxes=parse_box_sets(entry.get("startboxesSet"), opaque_keys=True),
        )
    return maps


def _optional_mapping(value: Any, label: str) -> Mapping[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be a mapping, got {type(value).__name__}")
    return value


def _optional_list(value: Any, label: str) -> list[Any]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError(f"{label} must be a list, got {type(value).__name__}")
    return value


def _parse_layout(entry: Any, points: Mapping[str, Any]) -> Layout:
    if not isinstance(entry, Mapping):
        raise ValueError(f"start position layout must be a mapping, got {type(entry).__name__}")
    team_count = _require_positive_int(entry["teamCount"], "teamCount")
    players_per_team = _require_positive_int(entry["playersPerTeam"], "playersPerTeam")
    side_entries = _optional_list(entry.get("sides"), "layout 'sides'")
    if len(side_entries) != team_count:
        raise ValueError(f"layout declares teamCount={team_count}, got {len(side_entries)} sides")
    sides = tuple(_parse_side(side, points, players_per_team) for side in side_entries)
    return Layout(team_count, players_per_team, sides)


def _parse_side(
    side: Any, points: Mapping[str, Any], players_per_team: int
) -> tuple[SpawnPoint, ...]:
    if not isinstance(side, Mapping):
        raise ValueError(f"layout side must be a mapping, got {type(side).__name__}")
    start_entries = _optional_list(side.get("starts"), "side 'starts'")
    if len(start_entries) != players_per_team:
        raise ValueError(
            f"layout side declares playersPerTeam={players_per_team}, "
            f"got {len(start_entries)} starts"
        )
    spawn_points = []
    for start in start_entries:
        if not isinstance(start, Mapping):
            raise ValueError(f"start entry must be a mapping, got {type(start).__name__}")
        spawn_id = start["spawnPoint"]
        if not isinstance(spawn_id, str):
            raise ValueError(f"spawnPoint must be a string, got {spawn_id!r}")
        point = points.get(spawn_id)
        if point is None:
            raise ValueError(f"unknown spawnPoint {spawn_id!r}")
        if not isinstance(point, Mapping):
            raise ValueError(f"position {spawn_id!r} must be a mapping, got {type(point).__name__}")
        role = start.get("role")
        if role is not None and not isinstance(role, str):
            raise ValueError(f"start role must be a string or None, got {role!r}")
        # the list calls the second map axis y; it is the engine's z
        spawn_points.append(
            SpawnPoint(
                id=spawn_id,
                x=_require_number(point["x"], f"{spawn_id}.x"),
                z=_require_number(point["y"], f"{spawn_id}.y"),
                role=role,
            )
        )
    return tuple(spawn_points)


def _require_positive_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{label} must be a positive int, got {value!r}")
    return value


def _require_number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ValueError(f"{label} must be a finite number, got {value!r}")
    return value


def _reject_json_constant(constant: str) -> Any:
    raise ValueError(f"non-standard JSON constant {constant!r}")


@functools.lru_cache(maxsize=4)
def _load(path: Path) -> dict[str, MapMetadata]:
    return parse_map_list(path.read_text(encoding="utf-8"))


def load_map_list(path: Path | None = None) -> dict[str, MapMetadata]:
    """The cached map list; empty when it has not been fetched.

    Reading never touches the network: run ``reason8 maps fetch`` once.
    """
    path = path or map_list_path()
    return _load(path) if path.exists() else {}


def run(args: argparse.Namespace) -> int:
    path = fetch_map_list()
    maps = load_map_list(path)
    with_positions = sum(metadata.start_positions is not None for metadata in maps.values())
    print(f"{path}: {len(maps)} maps, {with_positions} with recommended start positions")
    return 0
