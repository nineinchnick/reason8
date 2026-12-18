"""Files of an installed game version, read from its rapid package.

`reason8 headless setup` installs game versions with pr-downloader as rapid packages:
``rapid/<repo>/<tag>/versions.gz`` names each version's package, ``packages/<hash>.sdp``
lists its files, and ``pool/`` holds their content.
"""

from __future__ import annotations

import functools
import gzip
from pathlib import Path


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
            for line in file:
                # tag, package hash, dependencies, name
                fields = line.rstrip("\n").split(",", 3)
                if len(fields) != 4 or fields[3] not in remaining:
                    continue
                package = data_dir / "packages" / f"{fields[1]}.sdp"
                if not package.is_file():
                    continue
                game = fields[3]
                found[game] = package
                remaining.remove(game)
                if not remaining:
                    return found
    return found


def read_package(data_dir: Path, package: Path, prefix: str) -> dict[str, bytes]:
    """Files of a rapid package under `prefix` (compared in lower case), keyed by the rest
    of their path.

    A package is a gzipped list of entries: name length (1 byte), name, MD5 (16),
    CRC32 (4), size (4). The content is in pool/<first two hex digits>/<the rest>.gz.
    """
    index = gzip.decompress(package.read_bytes())
    files: dict[str, bytes] = {}
    offset = 0
    while offset < len(index):
        name_length = index[offset]
        name = index[offset + 1 : offset + 1 + name_length].decode("utf-8")
        digest = index[offset + 1 + name_length : offset + 17 + name_length].hex()
        offset += 1 + name_length + 16 + 4 + 4
        if name.lower().startswith(prefix):
            pooled = data_dir / "pool" / digest[:2] / f"{digest[2:]}.gz"
            found = pooled.stat()
            times = (found.st_mtime_ns, found.st_ctime_ns)
            files[name[len(prefix) :]] = _pooled(pooled, found.st_size, *times)
    return files


# Versions share most of their files: the unit files of 191 versions are 186,423 entries of
# 3,053 pooled files. The size and times in the key let a file replaced in place be read
# again, even with its modification time put back.
@functools.lru_cache(maxsize=8192)
def _pooled(path: Path, size: int, modified_ns: int, changed_ns: int) -> bytes:
    return gzip.decompress(path.read_bytes())
