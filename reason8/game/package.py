"""Files of an installed game version, read from its rapid package.

`reason8 headless setup` installs game versions with pr-downloader as rapid packages:
``rapid/<repo>/<tag>/versions.gz`` names each version's package, ``packages/<hash>.sdp``
lists its files, and ``pool/`` holds their content.
"""

from __future__ import annotations

import gzip
import re
import struct
from pathlib import Path

_HEX_HASH = re.compile(r"[0-9a-fA-F]+")


def find_game_package(data_dir: Path, game: str) -> Path:
    """The rapid package (.sdp) of an installed game version, looked up by its name."""
    package = game_packages(data_dir, {game}).get(game)
    if package is not None:
        return package
    raise SystemExit(
        f"game {game!r} is not installed under {data_dir} (see `reason8 headless setup`)"
    )


def game_packages(data_dir: Path, games: set[str]) -> dict[str, Path]:
    remaining = games.copy()
    found = {}
    if not remaining:
        return found
    for versions in sorted(data_dir.glob("rapid/*/*/versions.gz")):
        with gzip.open(versions, "rt", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                stripped = line.rstrip("\r\n")
                if not stripped:
                    continue
                # tag, package hash, dependencies, name
                fields = stripped.split(",", 3)
                if len(fields) != 4:
                    raise ValueError(f"malformed line {line_number} in {versions}: {stripped!r}")
                tag, package_hash, _dependencies, name = fields
                if not tag or not name or _HEX_HASH.fullmatch(package_hash) is None:
                    raise ValueError(
                        f"invalid fields on line {line_number} in {versions}: {stripped!r}"
                    )
                if name not in remaining:
                    continue
                package = data_dir / "packages" / f"{package_hash}.sdp"
                if not package.is_file():
                    continue
                found[name] = package
                remaining.remove(name)
                if not remaining:
                    return found
    return found


def read_package(data_dir: Path, package: Path, prefix: str) -> dict[str, bytes]:
    """Files of a rapid package under `prefix` (compared in lower case), keyed by the rest
    of their path.

    A package is a gzipped list of entries: name length (1 byte), name, MD5 (16),
    CRC32 (4), size (4, big-endian). The content is in
    ``pool/<first two hex digits>/<the rest>.gz``.
    """
    prefix = prefix.lower()
    index = gzip.decompress(package.read_bytes())
    files: dict[str, bytes] = {}
    seen_names: dict[str, str] = {}
    offset = 0
    while offset < len(index):
        name_length = index[offset]
        if name_length == 0:
            raise ValueError(
                f"empty entry name in rapid package index {package} at offset {offset}"
            )
        entry_end = offset + 1 + name_length + 16 + 4 + 4
        if entry_end > len(index):
            raise ValueError(
                f"truncated rapid package index {package}: need {entry_end} bytes, "
                f"have {len(index)}"
            )
        name = index[offset + 1 : offset + 1 + name_length].decode("utf-8")
        digest = index[offset + 1 + name_length : offset + 17 + name_length].hex()
        _, expected_size = struct.unpack_from(">II", index, offset + 17 + name_length)
        offset = entry_end
        lowered = name.lower()
        if lowered.startswith(prefix):
            rest_lower = lowered[len(prefix) :]
            if rest_lower in seen_names:
                raise ValueError(
                    f"case collision in {package}: {seen_names[rest_lower]!r} and {name!r}"
                )
            seen_names[rest_lower] = name
            pooled = data_dir / "pool" / digest[:2] / f"{digest[2:]}.gz"
            content = gzip.decompress(pooled.read_bytes())
            if len(content) != expected_size:
                raise ValueError(
                    f"size mismatch for {name!r} in {package}: expected {expected_size} bytes, "
                    f"got {len(content)}"
                )
            files[name[len(prefix) :]] = content
    return files
