"""Copy the data directory to and from the private S3 bucket.

Usage::

    export REASON8_S3_URI=s3://<bucket>            # or pass --s3-uri
    uv run reason8 sync push --dry-run             # what the push would copy, per area
    uv run reason8 sync push                       # what is expensive to recompute
    uv run reason8 sync pull                       # and from it on another machine
    uv run reason8 sync push datasets samples      # areas outside the default
    uv run reason8 sync pull replays --since 2026-11-01 --until 2026-11-08 --dry-run
    uv run reason8 sync pull replays --match '*Rosetta*'

The bucket is the shared copy and the local data directory a working copy (ADR 0010), with the
same relative paths on both sides. The areas are:

``replays``
    raw ``.sdfz`` replays in daily partitions (``date=YYYY-MM-DD/``), and ``manifest.parquet``;
``tables``
    the Parquet tables of the parsed replays (``reason8 parse``) in daily partitions, and
    ``_index.jsonl``;
``matches``
    the cached match dumps (``.parquet``) and other downloaded ``.json``;
``models``
    the trained networks and baselines of ``models/``, at any depth: ``.pt``, ``.r8onnx``,
    ``.r8army`` and ``.json`` files and the files named by model manifests, excluding the
    ``.checkpoint.pt`` files of trainings that did not finish;
``datasets``
    the derived tables: of each table the code builds (`dataset_families`: the decision,
    policy, army and openings tables), the newest complete version, ``datasets/<name>_v<n>``,
    every file in it;
``samples``
    the samples the networks learn from: of each cache (`sample_families`: the builders'
    policy and the army model), the newest complete version, ``cache/<name>_v<n>``, every
    file in it;
``state``
    the game state of re-simulated replays (``reason8 headless batch``, ``reason8 cloud``): a
    state file (``.jsonl.gz``) and its Parquet tables per game, in daily partitions.

A batch in another state format writes to a folder of its own, ``state-<name>`` (e.g.
``state-v8``), so formats don't mix; such an area has the layout of ``state``.

With no area named, ``sync`` copies what is expensive to recompute (`DEFAULT_AREAS`): the
replays (fetched at one request a second), the parsed tables, the match dumps, the state the
tables are built from (`reason8.context.table.STATE_AREA`, re-simulating it takes days) and
the models (GPU hours of training each). ``datasets`` and ``samples`` are copied only when
named: they rebuild from the state in hours, and their formats change often. So are ``state``
(an earlier format) and the other ``state-<name>`` areas (``reason8 sync pull state-v7``).

The newest complete version is the highest-numbered directory of the family that has its
``manifest.json`` (written last), on the side copied from: a version built by a branch not
merged yet is copied as soon as it is complete, and a new version needs no change here. Earlier
versions are not copied, so the bucket holds one complete copy of each family. The samples of
the builders' policy hard-link the arrays they share with earlier versions (most of
``policy_samples_v6`` is that of ``policy_samples_v4`` and ``v2``); S3 has no hard links, so
each version would be another full copy, three times the space for the three. The copy of the
newest one holds every file's full contents: it stands on its own, and a pull makes a complete
cache that needs no earlier version and shares no space with one.

For a versioned directory, sync copies the root manifest only after every payload transfer
succeeds. A filtered sync leaves that manifest alone. Once the destination has a manifest,
sync can repair a copy of that build. A small record in ``.sync/``, outside the data being
copied, binds an unfinished version to its source manifest before any files move. This keeps
two writers or a later retry from combining different builds under one manifest.

A file is copied when the other side doesn't have it or has it with a different size; nothing is
ever deleted on either side. Each transfer phase uses one pool of ``--jobs`` threads, which
also send the parts of large files (S3 multipart transfers); a file whose transfer was
interrupted is missing on the other side and is copied again, whole, by the next run. Other
files in these directories (``.part`` and ``.tmp`` files, hidden files, leftovers of earlier
formats, files in the wrong partition) are not copied, and data files outside the date
partitions (the earlier, flat layout) stop the sync until they have been moved. The bookkeeping
files (``manifest.parquet``, ``_index.jsonl``) are merged instead of copied, so rows written on
different machines all survive: manifest rows by match, the later ``updated_at`` winning; index
entries by replay file, the copied side winning. ``--match`` (file names) and
``--since``/``--until`` (partitions; ``--until`` is exclusive) copy only some data files and
leave the bookkeeping files alone; areas without partitions have no files in a date range.
``push`` writes only to the bucket and ``pull`` only to the data directory.
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import re
import sys
import threading
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile

from reason8.data import download, storage
from reason8.data.storage import Bucket
from reason8.headless.state import STATE_SUFFIX
from reason8.headless.tables import TABLE_SUFFIX
from reason8.paths import LayoutError, data_dir, partition, partition_in_range
from reason8.replays import parse, tables

PUSH = "push"
PULL = "pull"
DEFAULT_JOBS = 8
LOCAL_SIDE = "data directory"
BUCKET_SIDE = "bucket"
#: The area of re-simulated state; ``state-<name>`` areas have its layout.
STATE_AREA = "state"
STATE_AREA_SUFFIX_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
#: Files being written or left by an interrupted run.
UNFINISHED = ("*.part", "*.tmp")
#: The directory of a version of a dataset or a sample cache: ``policy_samples_v6``.
VERSIONED_NAME = re.compile(r"(?P<stem>[A-Za-z0-9_]+?)_v(?P<version>[0-9]+)")
#: Every dataset and sample cache writes its ``manifest.json`` last.
COMPLETE_MARKER = "manifest.json"


def dataset_families() -> tuple[str, ...]:
    """The directories the code builds its derived tables in today, relative to the data
    directory (``datasets/context_v4``, ...): each one names a family of versions."""
    from reason8.context import army, policy, table
    from reason8.openings import dataset

    return relative_directories(module.dataset_dir() for module in (table, policy, army, dataset))


def sample_families() -> tuple[str, ...]:
    """The directories the code writes the samples the networks learn from to today, relative
    to the data directory (``cache/policy_samples_v4``, ...): each one names a family."""
    from reason8.army import samples as army_samples
    from reason8.policy import samples as policy_samples

    return relative_directories(module.cache_dir() for module in (policy_samples, army_samples))


def current_state_area() -> str:
    """The state area the tables are built from (``state-v8``)."""
    from reason8.context import table

    return table.STATE_AREA


def relative_directories(directories: Iterable[Path]) -> tuple[str, ...]:
    root = data_dir()
    return tuple(directory.relative_to(root).as_posix() for directory in directories)


def family(directory: str) -> tuple[str, str]:
    """The parent and the name without its version of a versioned directory:
    ``cache/policy_samples_v4`` -> ``("cache", "policy_samples")``."""
    parent, _, name = directory.rpartition("/")
    match = VERSIONED_NAME.fullmatch(name)
    if match is None:
        raise ValueError(f"{directory!r} is not a versioned directory (<name>_v<number>)")
    return parent, match["stem"]


def newest_complete(
    directory: str, names: Iterable[str], is_complete: Callable[[str], bool]
) -> str | None:
    """The newest complete version of the family ``directory`` belongs to, among the
    directory names ``names`` of its parent: the highest-numbered one whose
    `COMPLETE_MARKER` ``is_complete(path)`` finds."""
    parent, stem = family(directory)
    versions = []
    for name in names:
        match = VERSIONED_NAME.fullmatch(name)
        if match is not None and match["stem"] == stem:
            versions.append((int(match["version"]), name))
    for _, name in sorted(versions, reverse=True):
        path = f"{parent}/{name}"
        if is_complete(f"{path}/{COMPLETE_MARKER}"):
            return path
    return None


@dataclass(frozen=True)
class Area:
    #: Shell patterns of the data files to copy.
    patterns: tuple[str, ...]
    #: Bookkeeping files and how to merge them: ``merge(destination, source)`` returns the
    #: merged contents, or ``None`` when the destination already holds everything.
    merged_files: dict[str, Callable[[bytes, bytes], bytes | None]] = field(default_factory=dict)
    #: Whether the data files are kept in date partitions (`reason8.paths`) or at the top.
    partitioned: bool = False
    #: Whether the data files lie at any depth below the area's directories instead.
    nested: bool = False
    #: Shell patterns of file names not copied though they match `patterns`.
    excluded: tuple[str, ...] = UNFINISHED
    #: The versioned directories whose newest complete version the area copies (`newest_complete`),
    #: as the code names them, relative to the data directory and the same in the bucket;
    #: ``None`` for the one directory of the area's name.
    families: Callable[[], tuple[str, ...]] | None = None
    referenced_files: Callable[[Iterable[str], Callable[[str], bytes]], set[str]] | None = None

    @property
    def completion_marker(self) -> str | None:
        return COMPLETE_MARKER if self.families else None


def model_payloads(paths: Iterable[str], read: Callable[[str], bytes]) -> set[str]:
    from reason8.bot.build import ARMY_GENERAL_MANIFEST, model_files

    payloads = set()
    for path in paths:
        manifest = PurePosixPath(path)
        if manifest.name != ARMY_GENERAL_MANIFEST or not all(map(safe_file_name, manifest.parts)):
            continue
        try:
            contents = json.loads(read(path))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise LayoutError(f"cannot read model manifest {path}: {error}") from error
        if not isinstance(contents, dict):
            raise LayoutError(f"model manifest {path} must be a JSON object")
        for entry in model_files(contents):
            name = entry["file"]
            if not isinstance(name, str) or not safe_file_name(name):
                raise LayoutError(f"model manifest {path} has unsafe file entry {name!r}")
            payloads.add((manifest.parent / name).as_posix())
    return payloads


#: Data files at any depth, for the areas whose layout their own code decides.
EVERY_FILE = ("*",)

AREAS = {
    download.REPLAYS_DIRECTORY: Area(
        ("*.sdfz",), {download.MANIFEST_NAME: download.merge_manifests}, partitioned=True
    ),
    tables.AREA: Area(
        ("*" + tables.SUFFIX,), {tables.INDEX_NAME: parse.merge_indexes}, partitioned=True
    ),
    "matches": Area(("*.parquet", "*.json")),
    "models": Area(
        ("*.pt", "*.r8onnx", "*.r8army", "*.json"),
        nested=True,
        excluded=(*UNFINISHED, "*.checkpoint.pt"),
        referenced_files=model_payloads,
    ),
    "datasets": Area(EVERY_FILE, nested=True, families=dataset_families),
    "samples": Area(EVERY_FILE, nested=True, families=sample_families),
    STATE_AREA: Area(("*" + STATE_SUFFIX, "*" + TABLE_SUFFIX), partitioned=True),
}


#: The areas ``sync`` copies when none is named, before the current state area: what is
#: expensive to recompute.
DEFAULT_AREAS = (download.REPLAYS_DIRECTORY, tables.AREA, "matches", "models")


def default_areas() -> list[str]:
    """The areas ``sync`` copies when none is named: `DEFAULT_AREAS` and the state area the
    tables are built from."""
    return [*DEFAULT_AREAS, current_state_area()]


def is_area_name(area_name: str) -> bool:
    """Whether `area_name` is an area: one of `AREAS`, or ``state-<name>``."""
    return area_name in AREAS or is_state_area_name(area_name)


def is_state_area_name(area_name: str) -> bool:
    """Whether `area_name` holds re-simulated state: ``state`` or ``state-<name>``, where the
    name is letters, digits, ``.``, ``_`` and ``-``."""
    suffix = area_name.removeprefix(STATE_AREA + "-")
    return area_name == STATE_AREA or (
        suffix != area_name and bool(STATE_AREA_SUFFIX_PATTERN.fullmatch(suffix))
    )


def find_area(area_name: str) -> Area:
    """The area of that name; a ``state-<name>`` area has the layout of ``state``."""
    if area_name in AREAS:
        return AREAS[area_name]
    if is_state_area_name(area_name):
        return AREAS[STATE_AREA]
    raise KeyError(f"unknown area {area_name!r}; choose from {list(AREAS)} or state-<name>")


def area_directories(
    area_name: str,
    area: Area,
    direction: str,
    root: Path,
    bucket: Bucket,
    log: Callable[[str], None],
) -> list[str]:
    """The directories an area copies, relative to the data directory: the area's own, or the
    newest complete version of each family on the side copied from."""
    if area.families is None:
        return [area_name]
    directories = []
    for directory in area.families():
        parent, stem = family(directory)
        if direction == PUSH:
            names = [path.name for path in (root / parent).glob(f"{stem}_v*") if path.is_dir()]
            newest = newest_complete(directory, names, lambda path: (root / path).is_file())
        else:
            names = bucket.list_directories(f"{parent}/{stem}_v")
            newest = newest_complete(directory, names, bucket.exists)
        if newest is None:
            side = LOCAL_SIDE if direction == PUSH else BUCKET_SIDE
            log(f"no complete {parent}/{stem}_v* in the {side}")
        else:
            directories.append(newest)
    return directories


@dataclass
class SyncSummary:
    files: int = 0
    already_there: int = 0
    copied: int = 0
    bytes: int = 0
    merged: list[str] = field(default_factory=list)


def is_data_name(name: str, area: Area, *, referenced: bool = False) -> bool:
    """Whether a file name is one of the area's data files (wherever it lies)."""
    return (
        name not in area.merged_files
        and safe_file_name(name)
        and (referenced or any(fnmatch.fnmatchcase(name, pattern) for pattern in area.patterns))
        and not any(fnmatch.fnmatchcase(name, pattern) for pattern in area.excluded)
    )


def is_data_file(
    relative_path: str,
    area: Area,
    match: str | None = None,
    since: date | None = None,
    until: date | None = None,
    *,
    referenced: bool = False,
) -> bool:
    """Whether a path relative to the area's directory is a data file in its place, and
    selected.

    In a partitioned area a data file lies in the partition of its name, and ``since`` and
    ``until`` select partitions; in a nested area it lies at any depth, in directories whose
    names don't start with a dot; elsewhere it lies at the top. Only partitions are in a date
    range.
    """
    path = PurePosixPath(relative_path)
    name, parent = path.name, str(path.parent)
    if area.partitioned:
        in_place = parent == partition(name) and partition_in_range(parent, since, until)
    elif area.nested:
        in_place = (
            all(safe_file_name(part) for part in path.parts) and since is None and until is None
        )
    else:
        in_place = parent == "." and since is None and until is None
    return (
        in_place
        and is_data_name(name, area, referenced=referenced)
        and (match is None or fnmatch.fnmatchcase(name, match))
    )


def safe_file_name(name: str) -> bool:
    return bool(name) and Path(name).name == name and not name.startswith(".")


def local_files(directory: Path) -> dict[str, int]:
    """Sizes of the files under ``directory`` at any depth, by path relative to it."""
    if not directory.is_dir():
        return {}
    return {
        path.relative_to(directory).as_posix(): path.stat().st_size
        for path in directory.rglob("*")
        if path.is_file()
    }


def check_layout(area_name: str, area: Area, sizes: dict[str, int], side: str) -> None:
    """Raise `LayoutError` when a partitioned area has data files outside its partitions."""
    if not area.partitioned:
        return
    flat = [path for path in sizes if "/" not in path and is_data_name(path, area)]
    if flat:
        raise LayoutError(
            f"{len(flat)} {area_name} files in the {side} are not in date partitions; move "
            "them into their partitions"
        )


def sync_area(
    bucket: Bucket,
    area_name: str,
    direction: str,
    *,
    data_directory: Path | None = None,
    match: str | None = None,
    since: date | None = None,
    until: date | None = None,
    jobs: int = DEFAULT_JOBS,
    dry_run: bool = False,
    log: Callable[[str], None] = print,
) -> SyncSummary:
    """Copy one area between the data directory and the bucket in ``direction``.

    Raises `LayoutError` for misplaced partitions or changes to a published version.
    """
    if direction not in (PUSH, PULL):
        raise ValueError(f"direction must be {PUSH!r} or {PULL!r}, not {direction!r}")
    area = find_area(area_name)
    root = data_directory or data_dir()
    summary = SyncSummary()
    marker = area.completion_marker
    selected = match is not None or since is not None or until is not None
    payloads: list[tuple[str, int]] = []
    manifests: list[tuple[str, int]] = []
    for directory in area_directories(area_name, area, direction, root, bucket, log):
        local_sizes = local_files(root / directory)
        bucket_sizes = bucket.list_files(directory)
        check_layout(area_name, area, local_sizes, LOCAL_SIDE)
        check_layout(area_name, area, bucket_sizes, BUCKET_SIDE)
        source_sizes, destination_sizes = (
            (local_sizes, bucket_sizes) if direction == PUSH else (bucket_sizes, local_sizes)
        )
        referenced = set()
        if area.referenced_files and since is None and until is None:
            folders = {
                path.parent
                for path in map(PurePosixPath, source_sizes)
                if (match is None or fnmatch.fnmatchcase(path.name, match))
                and not is_data_name(path.name, area)
                and is_data_name(path.name, area, referenced=True)
            }
            candidates = (path for path in source_sizes if PurePosixPath(path).parent in folders)
            read = source_reader(bucket, direction, root, directory)
            referenced = area.referenced_files(candidates, read)
        paths = sorted(
            path
            for path in source_sizes
            if not (selected and path == marker)
            and is_data_file(path, area, match, since, until, referenced=path in referenced)
        )
        if marker is not None and not selected:
            # Readers discover complete shards by listing the split directory.
            # Publishing over an extra shard would include it in training.
            for path in sorted(destination_sizes.keys() - source_sizes.keys()):
                if is_data_file(path, area):
                    raise LayoutError(
                        f"cannot {direction} {directory}: destination has extra file {path}"
                    )
        if marker is not None and paths:
            destination_sizes = reusable_version_files(
                directory,
                marker,
                bucket=bucket,
                root=root,
                direction=direction,
                destination=destination_sizes,
                dry_run=dry_run,
            )
        changed = [path for path in paths if destination_sizes.get(path) != source_sizes[path]]
        summary.files += len(paths)
        summary.already_there += len(paths) - len(changed)
        for path in changed:
            batch = manifests if path == marker else payloads
            batch.append((f"{directory}/{path}", source_sizes[path]))

    for batch in (payloads, manifests):
        if not batch:
            continue
        summary.copied += len(batch)
        summary.bytes += sum(size for _, size in batch)
        if dry_run:
            for relative_path, size in batch:
                log(f"would {direction} {relative_path} ({size / 1e6:.2f} MB)")
            continue
        copy_files(bucket, batch, direction, root, jobs, log)

    for name, merge in area.merged_files.items() if not selected else ():
        if merge_file(bucket, area_name, name, merge, direction, root / area_name, dry_run):
            summary.merged.append(name)
            log(f"{'would merge' if dry_run else 'merged'} {area_name}/{name} ({direction})")
    return summary


def reusable_version_files(
    directory: str,
    marker: str,
    *,
    bucket: Bucket,
    root: Path,
    direction: str,
    destination: dict[str, int],
    dry_run: bool,
) -> dict[str, int]:
    manifest = source_reader(bucket, direction, root, directory)(marker)
    if marker in destination:
        other = PULL if direction == PUSH else PUSH
        if source_reader(bucket, other, root, directory)(marker) == manifest:
            return destination
    else:
        digest = hashlib.sha256(manifest).hexdigest().encode()
        # Files left by an older sync without a manifest have no known source.
        # Keep recopying them through retries until we publish this build.
        refresh = b"refresh " + digest
        reservation = reserve_version(
            directory,
            refresh if destination else digest,
            bucket=bucket,
            root=root,
            direction=direction,
            dry_run=dry_run,
        )
        if reservation == digest:
            return destination
        if reservation == refresh:
            return {}
    side = BUCKET_SIDE if direction == PUSH else LOCAL_SIDE
    raise LayoutError(
        f"cannot {direction} {directory}: the {side} has a different build of this version"
    )


def reserve_version(
    directory: str,
    value: bytes,
    *,
    bucket: Bucket,
    root: Path,
    direction: str,
    dry_run: bool,
) -> bytes:
    # Keep the reservation outside the directory whose contents the rebuild hashes.
    record = f".sync/{directory}.sha256"
    if direction == PUSH:
        if not dry_run and bucket.write_once(record, value):
            return value
        existing = bucket.read(record)
        if existing is None:
            if dry_run:
                return value
            raise FileNotFoundError(f"missing sync reservation {record} in the bucket")
        return existing
    target = root / record
    if dry_run:
        return target.read_bytes() if target.exists() else value
    if reserve_local(target, value):
        return value
    return target.read_bytes()


def reserve_local(target: Path, digest: bytes) -> bool:
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, delete_on_close=False) as temporary:
        temporary.write(digest)
        temporary.close()
        try:
            target.hardlink_to(temporary.name)
        except FileExistsError:
            return False
    return True


def source_reader(
    bucket: Bucket, direction: str, root: Path, directory: str
) -> Callable[[str], bytes]:
    def read(path: str) -> bytes:
        if direction == PUSH:
            return (root / directory / path).read_bytes()
        contents = bucket.read(f"{directory}/{path}")
        if contents is None:
            raise FileNotFoundError(f"missing {directory}/{path} in the bucket")
        return contents

    return read


def copy_files(
    bucket: Bucket,
    to_copy: list[tuple[str, int]],
    direction: str,
    root: Path,
    jobs: int,
    log: Callable[[str], None],
) -> None:
    """Copy files given by path relative to the data directory, logging each one copied."""
    sizes = dict(to_copy)
    count = 0
    lock = threading.Lock()

    def done(relative_path: str) -> None:
        nonlocal count
        with lock:
            count += 1
            log(
                f"{direction} [{count}/{len(sizes)}] {relative_path} "
                f"({sizes[relative_path] / 1e6:.2f} MB)"
            )

    if direction == PUSH:
        bucket.upload_files(
            ((root / relative_path, relative_path) for relative_path in sizes), jobs, done
        )
    else:
        for relative_path in sizes:
            (root / relative_path).parent.mkdir(parents=True, exist_ok=True)
        bucket.download_files(
            ((relative_path, root / relative_path) for relative_path in sizes), jobs, done
        )


def merge_file(
    bucket: Bucket,
    area_name: str,
    name: str,
    merge: Callable[[bytes, bytes], bytes | None],
    direction: str,
    local_directory: Path,
    dry_run: bool,
) -> bool:
    """Merge one bookkeeping file into the destination; ``True`` if the destination changed."""
    local_path = local_directory / name
    local_contents = local_path.read_bytes() if local_path.is_file() else None
    bucket_contents = bucket.read(f"{area_name}/{name}")
    source, destination = (
        (local_contents, bucket_contents)
        if direction == PUSH
        else (bucket_contents, local_contents)
    )
    if source is None:
        return False
    merged = source if destination is None else merge(destination, source)
    if merged is None:
        return False
    if dry_run:
        return True
    if direction == PUSH:
        bucket.write(f"{area_name}/{name}", merged)
    else:
        local_directory.mkdir(parents=True, exist_ok=True)
        temporary_path = local_path.with_name(local_path.name + ".tmp")
        temporary_path.write_bytes(merged)
        temporary_path.replace(local_path)
    return True


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "direction",
        choices=(PUSH, PULL),
        help="push: data directory to bucket; pull: bucket to data directory",
    )
    parser.add_argument(
        "areas",
        nargs="*",
        metavar="AREA",
        help=f"{', '.join(AREAS)} or state-<name> (default: {', '.join(DEFAULT_AREAS)} and the "
        "state the tables are built from)",
    )
    storage.add_uri_argument(parser)
    parser.add_argument(
        "--match", metavar="PATTERN", help="copy only the data files whose names match PATTERN"
    )
    parser.add_argument(
        "--since",
        type=date.fromisoformat,
        help="copy only the date partitions from this date (YYYY-MM-DD)",
    )
    parser.add_argument(
        "--until",
        type=date.fromisoformat,
        help="copy only the date partitions before this date (YYYY-MM-DD, exclusive)",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=DEFAULT_JOBS,
        help=f"threads for all the transfers, parts of large files included (default "
        f"{DEFAULT_JOBS})",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="list what would be copied, and how much per area"
    )


def run(args: argparse.Namespace) -> int:
    unknown_areas = [area_name for area_name in args.areas if not is_area_name(area_name)]
    if unknown_areas:
        print(
            f"unknown areas {unknown_areas}; choose from {list(AREAS)} or state-<name>",
            file=sys.stderr,
        )
        return 2
    bucket = storage.configured_bucket(args.s3_uri)
    if bucket is None:
        print(
            f"no S3 location: pass --s3-uri or set {storage.S3_URI_VARIABLE}",
            file=sys.stderr,
        )
        return 2
    print(
        f"{args.direction}: {data_dir()} and s3://{bucket.name}/{bucket.prefix}",
        file=sys.stderr,
    )
    total = SyncSummary()
    for area_name in args.areas or default_areas():
        summary = sync_area(
            bucket,
            area_name,
            args.direction,
            match=args.match,
            since=args.since,
            until=args.until,
            jobs=args.jobs,
            dry_run=args.dry_run,
            log=lambda line: print(line, file=sys.stderr),
        )
        merged = f"; merged {', '.join(summary.merged)}" if summary.merged else ""
        print(
            f"{area_name}: {summary.files} files, {summary.already_there} already there, "
            f"{summary.copied} {'to copy' if args.dry_run else 'copied'} "
            f"({describe_bytes(summary.bytes)}){merged}",
            file=sys.stderr,
        )
        total.files += summary.files
        total.copied += summary.copied
        total.bytes += summary.bytes
    print(
        f"total: {total.files} files, {total.copied} {'to copy' if args.dry_run else 'copied'} "
        f"({describe_bytes(total.bytes)})",
        file=sys.stderr,
    )
    return 0


def describe_bytes(count: int) -> str:
    return f"{count / 1e9:.2f} GB" if count >= 1e9 else f"{count / 1e6:.1f} MB"
