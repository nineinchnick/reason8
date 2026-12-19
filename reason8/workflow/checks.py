"""The checks before a build: what would stop it part way, found before it starts."""

from __future__ import annotations

import os
import shutil
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from reason8.game.package import game_packages
from reason8.headless import tables as state_tables
from reason8.jobs.hosts import Host

#: Folders that are disks of their own, mounted by hand: a write into one that is not
#: mounted lands on the disk under it.
SEPARATE_DISKS = (Path("/mnt/wsl/reason8-data"),)
GB = 1024**3


@dataclass(frozen=True)
class Check:
    subject: str
    problem: str | None
    detail: str = ""

    @property
    def failed(self) -> bool:
        return self.problem is not None


@dataclass(frozen=True, kw_only=True)
class Write:
    """What a step to run writes on a disk: `peak_gb` at most while it runs, `size_gb` once
    it is done; None when unknown. `freed_gb` is what it removes once done: an old output
    it replaced."""

    step: str
    target: Path
    peak_gb: float | None
    size_gb: float | None
    freed_gb: float = 0.0


def game_versions(content: Path, games: pl.DataFrame) -> Check:
    """Whether every game version the games' state names is installed in `content`;
    `games` has a ``game`` column, one row a game."""
    needed = Counter(games["game"].drop_nulls())
    installed = game_packages(content, set(needed))
    missing = sorted(set(needed) - set(installed))
    if not missing:
        return Check("game versions", None, f"{len(needed)} installed under {content}")
    listed = ", ".join(f"{version!r} ({needed[version]} games)" for version in missing)
    return Check("game versions", f"not installed under {content}: {listed}")


def state_tables_present(subject: str, stems: Iterable[Path]) -> list[Check]:
    """Games whose state has its ``game`` table but lacks another: a re-simulation that
    stopped while it wrote them. Games without a ``game`` table are not re-simulated yet,
    and the tables leave them out."""
    stems = list(stems)
    # one listing per folder of games, not a look-up per table and game
    listed = {folder: _names(folder) for folder in {stem.parent for stem in stems}}

    def has(stem: Path, table: str) -> bool:
        return f"{stem.name}.{table}{state_tables.TABLE_SUFFIX}" in listed[stem.parent]

    played = [stem for stem in stems if has(stem, "game")]
    lacking = Counter(
        table for stem in played for table in state_tables.TABLES if not has(stem, table)
    )
    checks = [Check(subject, None, f"{len(played):,} of {len(stems):,} games re-simulated")]
    checks.extend(
        Check(f"{subject} table {table}", f"missing in {count:,} re-simulated games")
        for table, count in sorted(lacking.items())
    )
    return checks


def replays_parsed(played: set[str], parsed: Iterable[str]) -> Check:
    """Whether the re-simulated games have their replays in the parsed tables: the tables
    leave out a game without them, and cannot be built from none."""
    usable = played & set(parsed)
    detail = f"{len(usable):,} of {len(played):,} re-simulated games parsed"
    if played and not usable:
        return Check("replay tables", f"none of {len(played):,} re-simulated games parsed")
    return Check("replay tables", None, detail)


def files_present(step: str, paths: Iterable[Path]) -> list[Check]:
    return [Check(f"{step} input", f"{path} is missing") for path in paths if not path.exists()]


def mounts(paths: Iterable[Path]) -> list[Check]:
    """Whether the paths that lead into a separate disk find it mounted."""
    checks = []
    for disk in SEPARATE_DISKS:
        users = sorted({path for path in paths if path.resolve().is_relative_to(disk)})
        if not users:
            continue
        if os.path.ismount(disk):
            checks.append(Check(f"mount {disk}", None, "mounted"))
            continue
        named = ", ".join(str(path) for path in users)
        checks.append(Check(f"mount {disk}", f"not mounted, and {named} lead there"))
    return checks


def disks(writes: list[Write], host: Host | None) -> list[Check]:
    """Whether each disk keeps its host's floor while the steps run in order: the steps
    before leave their size, the running one holds its peak."""
    floors, checks = _floors(host)
    files = _disk_files(host)
    left: dict[Path, float] = {}
    unknown: dict[Path, list[str]] = {}
    lowest: dict[Path, tuple[float, str]] = {}
    # what each disk file can still grow: a file at its full size takes nothing more
    growth: dict[Path, float] = {}
    for write in writes:
        disk = _mount_point(write.target.resolve())
        size = write.size_gb if write.size_gb is not None else write.peak_gb
        charges = [(disk, write.peak_gb, size, write.freed_gb)]
        if disk in files and write.peak_gb is not None and size is not None:
            room = growth.setdefault(disk, _growth_gb(disk, files[disk]))
            # deleting on the Linux disk does not shrink its file
            charges.append(
                (_mount_point(files[disk]), min(write.peak_gb, room), min(size, room), 0)
            )
            growth[disk] = room - min(size, room)
        for found, peak_gb, size_gb, freed_gb in charges:
            free = left.setdefault(found, shutil.disk_usage(found).free / GB)
            if peak_gb is None or size_gb is None:
                unknown.setdefault(found, []).append(write.step)
                continue
            if found not in lowest or free - peak_gb < lowest[found][0]:
                lowest[found] = (free - peak_gb, write.step)
            left[found] = free - size_gb + freed_gb
    for disk, (free_gb, step) in sorted(lowest.items()):
        floor = floors.get(disk, 0.0)
        detail = f"{free_gb:.0f} GB free at the lowest, during the {step}; floor {floor:.0f} GB"
        problem = (
            f"{detail}: would fall under the floor, {floor - free_gb:.0f} GB short"
            if free_gb < floor
            else None
        )
        checks.append(Check(f"disk {disk}", problem, detail))
    checks.extend(
        Check(f"disk {disk}", f"cannot be checked, disk peak unknown: {', '.join(steps)}")
        for disk, steps in sorted(unknown.items())
    )
    return checks


def _names(folder: Path) -> frozenset[str]:
    try:
        return frozenset(os.listdir(folder))
    except FileNotFoundError:
        return frozenset()


def _floors(host: Host | None) -> tuple[dict[Path, float], list[Check]]:
    """Each watched disk's mount point and the free GB its host keeps there: the highest of
    the floors set on its paths, under which no job starts or running jobs are stopped. A
    path that cannot be found fails, as it holds the host's jobs back."""
    floors: dict[Path, float] = {}
    unavailable = []
    if host is None:
        return floors, unavailable
    for path in sorted(set(host.disk_floor_gb) | set(host.disk_stop_gb)):
        found = Path(path).expanduser()
        if not found.exists():
            unavailable.append(Check(f"disk {path}", "has a floor, but cannot be found"))
            continue
        floor = max(host.disk_floor_gb.get(path, 0.0), host.disk_stop_gb.get(path, 0.0))
        disk = _mount_point(found.resolve())
        floors[disk] = max(floors.get(disk, 0.0), floor)
    return floors, unavailable


def _disk_files(host: Host | None) -> dict[Path, Path]:
    """The disks whose file system is a file on another disk (`disk_files` of the host), by
    their mount point."""
    if host is None:
        return {}
    return {
        _mount_point(Path(disk).expanduser()): Path(file).expanduser()
        for disk, file in sorted(host.disk_files.items())
    }


def _growth_gb(disk: Path, file: Path) -> float:
    """How much the file holding `disk` can still grow: up to the file system's size."""
    try:
        held = file.stat().st_size
    except FileNotFoundError:
        return 0.0
    return max(0.0, (shutil.disk_usage(disk).total - held) / GB)


def _mount_point(path: Path) -> Path:
    path = _existing(path)
    while not os.path.ismount(path) and path != path.parent:
        path = path.parent
    return path


def _existing(path: Path) -> Path:
    while not path.exists() and path != path.parent:
        path = path.parent
    return path
