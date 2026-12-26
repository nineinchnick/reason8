"""Where the repository and the local data directory are, and how the data is laid out.

The data directory defaults to ``data/`` at the repository root and can be overridden with the
``REASON8_DATA_DIR`` environment variable (useful in git worktrees that share one cache).

Replays, the tables of the parsed replays and state files are kept in daily partitions by the
date the match started, Hive style: ``replays/date=2026-11-01/<name>.sdfz``,
``tables/date=2026-11-01/2026-11-01.<table>.parquet``,
``state/date=2026-11-01/<name>.jsonl.gz``. The date is the first ten characters of the
replay's file name (``YYYY-MM-DD_HH-MM-SS-mmm_<map>_<engine>``); a file whose name does not
start with a date goes to ``date=unknown``. The S3 bucket uses the
same relative paths. Bookkeeping files (``manifest.parquet``, ``_index.jsonl``) stay at the top
of their directory. This module is the one place that knows the layout.
"""

from __future__ import annotations

import os
import re
from datetime import date
from pathlib import Path

#: The checkout this package runs from.
REPO_ROOT = Path(__file__).resolve().parents[1]

#: A partition directory is ``date=<YYYY-MM-DD>``, or ``date=unknown`` for undated names.
PARTITION_PREFIX = "date="
UNKNOWN_DATE = "unknown"
_DATE_PATTERN = re.compile(r"\d{4}-\d{2}-\d{2}")


class LayoutError(Exception):
    """Data files lie outside the date partitions (an older, flat layout)."""


def data_dir() -> Path:
    """Root of the local, git-ignored data cache."""
    env = os.environ.get("REASON8_DATA_DIR")
    if env:
        return Path(env)
    return REPO_ROOT / "data"


def main_checkout(root: Path = REPO_ROOT) -> Path | None:
    """The checkout that `root` is a linked git worktree of; ``None`` when it is not one.

    Read from git's own files, so that asking starts no process. ``OSError`` or ``ValueError``
    when they are damaged, cannot be read or point to a repository that is not there."""
    pointer = root / ".git"
    if not is_present(pointer) or pointer.is_dir():
        return None
    label, _, location = pointer.read_text(encoding="utf-8").strip().partition(": ")
    if label != "gitdir" or not location:
        raise ValueError(f"not a git worktree's pointer: {pointer}")
    git_dir = root / location
    if not is_present(git_dir):
        raise FileNotFoundError(f"{pointer} points to a missing folder: {git_dir}")
    common_file = git_dir / "commondir"
    if not is_present(common_file):
        if is_present(git_dir / "objects"):
            return None  # a submodule, which is a repository of its own
        raise FileNotFoundError(f"a worktree's folder without its commondir: {git_dir}")
    common = (git_dir / common_file.read_text(encoding="utf-8").strip()).resolve()
    if not is_present(common / "objects"):
        raise FileNotFoundError(f"{common_file} points to no repository: {common}")
    if (common / "worktrees" / git_dir.name).resolve() != git_dir.resolve():
        raise ValueError(f"{common_file} points to a repository without this worktree: {common}")
    # the worktree of a bare repository has no main checkout
    return common.parent if common.name == ".git" else None


def is_present(path: Path) -> bool:
    """Whether `path` is there. Unlike ``Path.exists``, it raises ``OSError`` when that cannot be
    told: a folder on the way may not be entered, or a link leads to a disk not mounted."""
    for place in (path, *path.parents):
        try:
            place.lstat()
        except FileNotFoundError:
            continue
        place.stat()
        return place == path
    return False


def file_date(name: str) -> date | None:
    """The date a file name starts with (``YYYY-MM-DD``), or ``None``."""
    prefix = name[:10]
    if not _DATE_PATTERN.fullmatch(prefix):
        return None
    try:
        return date.fromisoformat(prefix)
    except ValueError:
        return None


def partition(name: str) -> str:
    """The partition directory of a file: ``date=YYYY-MM-DD`` or ``date=unknown``."""
    found = file_date(name)
    return PARTITION_PREFIX + (found.isoformat() if found else UNKNOWN_DATE)


def partitioned_name(name: str) -> str:
    """Path of a file relative to its area, e.g. ``date=2026-11-01/<name>``."""
    return f"{partition(name)}/{name}"


def partitioned_path(directory: Path, name: str) -> Path:
    """Where a file of that name is kept in ``directory`` (e.g. ``data/replays``)."""
    return directory / partition(name) / name


def partition_in_range(
    partition_name: str, since: date | None = None, until: date | None = None
) -> bool:
    """Whether a partition directory lies in ``since`` (inclusive) .. ``until`` (exclusive).

    Without bounds every partition does; with any bound ``date=unknown`` doesn't.
    """
    if not partition_name.startswith(PARTITION_PREFIX):
        return False
    if since is None and until is None:
        return True
    found = file_date(partition_name.removeprefix(PARTITION_PREFIX))
    return (
        found is not None and (since is None or found >= since) and (until is None or found < until)
    )


def find_files(
    directory: Path, pattern: str, *, since: date | None = None, until: date | None = None
) -> list[Path]:
    """Files matching ``pattern`` in ``directory``, sorted by name.

    Without a date range, every matching file at any depth, so a flat directory works too.
    With one, only the files in the partitions of that range.
    """
    if since is None and until is None:
        found = directory.rglob(pattern)
    else:
        found = (
            path
            for partition_directory in directory.glob(PARTITION_PREFIX + "*")
            if partition_directory.is_dir()
            and partition_in_range(partition_directory.name, since, until)
            for path in partition_directory.glob(pattern)
        )
    return sorted((path for path in found if path.is_file()), key=lambda path: path.name)


def unpartitioned_files(directory: Path, pattern: str) -> list[Path]:
    """Data files lying directly in ``directory`` instead of in its partitions."""
    return sorted(path for path in directory.glob(pattern) if path.is_file())


def require_partitioned(directory: Path, pattern: str) -> None:
    """Raise `LayoutError` when ``directory`` still holds data files outside the partitions."""
    flat = unpartitioned_files(directory, pattern)
    if flat:
        raise LayoutError(
            f"{len(flat)} files matching {pattern} in {directory} are not in date partitions; "
            "move them into their partitions"
        )
