"""What the plan remembers between runs, so that it reads no input twice.

The slow parts of a plan read files that do not change once written: a game's state
tables, a game version's package and a day's replay tables. The plan keeps their results
in `<data>/cache/workflow-plan/`, each keyed by what identifies the file without opening
it: its path, size, modification and change times. A file that is new or has another key
is read again. The rebuild's own functions compute every result; this module only
remembers them, and lends the cached versions to the rebuild's code while a plan runs
(`lent`), so that the fingerprints it takes are the rebuild's.

A cache file starts with a line that names the code that wrote it, the data directory
and a checksum of the rest. One that cannot be read, fails its checksum, was written by
other code or for another data directory is ignored and written anew. Writes go to a
temporary name first, so two plans at once leave one complete file, never a mixed one.
"""

from __future__ import annotations

import gzip
import hashlib
import inspect
import io
import json
import os
import stat
import sys
import time
import uuid
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import polars as pl

from reason8.context import rebuild
from reason8.context import table as decision_table
from reason8.game import package as game_package
from reason8.game import unitdefs
from reason8.headless import tables as state_tables
from reason8.paths import data_dir
from reason8.replays import tables as replay_tables

AREA = Path("cache") / "workflow-plan"
GAME_STATES_FILE = "game-states.arrow"
UNIT_FILES_FILE = "unit-files.json"
REPLAY_DAYS_FILE = "replay-days.json"
#: Unit files' hashes of this many sets of game versions are kept, the latest used first.
UNIT_FILE_SETS = 16
#: ``game`` tables read in one call: few enough that their progress shows every few seconds.
READ_TOGETHER = 500
#: A part that takes longer says how far it got this often.
PROGRESS_EVERY_SECONDS = 5

type FileKey = tuple[int, int, int] | None
_KEY_COLUMNS = ("path", "size", "modified_ns", "changed_ns")
#: The columns `table.game_states` returns, as it returns them for no game.
_GAME_SCHEMA = dict(decision_table.game_states(Path("/nonexistent"), []).schema)
#: A ``game`` table without rows is kept as one row with this number and no values.
_NO_ROWS = -1
#: The rebuild's own functions, taken when this module is loaded, before any is lent.
_ORIGINALS = {
    "game_states": decision_table.game_states,
    "unit_files": rebuild._unit_files,
    "stored_replays": replay_tables.stored_replays,
}
#: The cache lent to the rebuild's modules now, if any: one at a time.
_lent_to: list[PlanCache] = []


def directory() -> Path:
    return data_dir() / AREA


def code_version() -> str:
    """A hash of the code whose results are kept: a change to any of it empties the cache."""
    digest = hashlib.sha256(pl.__version__.encode())
    modules = (
        sys.modules[__name__],
        rebuild,
        decision_table,
        game_package,
        unitdefs,
        replay_tables,
    )
    for module in modules:
        digest.update(Path(inspect.getfile(module)).read_bytes())
    return digest.hexdigest()


class Progress:
    """One line on stderr when a slow part starts and one when it ends, so that the plan on
    stdout can be piped."""

    def __init__(self, stream=None) -> None:
        self.stream = stream if stream is not None else sys.stderr

    @contextmanager
    def part(self, what: str) -> Iterator[dict[str, str]]:
        """Reports `what` before the block, and after it the seconds and the block's
        `outcome`, which it sets in the dictionary it is given."""
        self.say(f"{what} ...")
        started = time.monotonic()
        report: dict[str, str] = {}
        yield report
        outcome = report.get("outcome")
        done = f"{outcome}, " if outcome else ""
        self.say(f"{what}: {done}{time.monotonic() - started:.1f} s")

    def say(self, line: str) -> None:
        print(line, file=self.stream, flush=True)


class PlanCache:
    """The cached results of one plan, loaded from `root` and saved back by `save`.

    With `refresh` the files are not read: every result is computed again and the files
    rewritten.
    """

    def __init__(self, root: Path, progress: Progress, *, refresh: bool = False) -> None:
        self.root = root
        self.progress = progress
        self.version = code_version()
        self.data = str(data_dir().absolute())
        self._states = self._empty_states() if refresh else self._load_states()
        self._unit_sets = [] if refresh else self._load_unit_sets()
        self._days = {} if refresh else self._load_days()
        self._changed: set[str] = (
            {GAME_STATES_FILE, UNIT_FILES_FILE, REPLAY_DAYS_FILE} if refresh else set()
        )
        self._day_counts = {"cached": 0, "read": 0}

    # --- the cached calls

    def game_states(self, directory: Path, replays: Iterable[str]) -> pl.DataFrame:
        """`table.game_states`, reading only the ``game`` tables not seen with their key."""
        names = list(replays)
        with self.progress.part(f"game tables of {len(names):,} games in {directory}") as report:
            return self._game_states(directory, names, report)

    def unit_files(self, content: Path, states: pl.DataFrame) -> str:
        """`rebuild._unit_files`, computed again only for a set of game versions whose
        packages are new or have another key, or whose pooled files are gone or have
        another size. A pooled file is named by its checksum, so its name and size stand
        for its content."""
        games = set(states["game"].drop_nulls())
        packages = game_package.game_packages(content, games)
        key = [
            [game, str(path), *(_file_key(path) or ())] for game, path in sorted(packages.items())
        ]
        what = f"unit files of {len(packages):,} game versions in {content}"
        with self.progress.part(what) as report:
            for index, entry in enumerate(self._unit_sets):
                if entry["key"] != key or not _pool_intact(entry["pool"]):
                    continue
                self._unit_sets.insert(0, self._unit_sets.pop(index))
                if index:
                    self._changed.add(UNIT_FILES_FILE)
                report["outcome"] = "from the cache"
                return entry["digest"]
            digest = _ORIGINALS["unit_files"](content, states)
            pool = _pool_files(content, packages.values())
            self._unit_sets = [
                {"key": key, "digest": digest, "pool": pool},
                *(entry for entry in self._unit_sets if entry["key"] != key),
            ][:UNIT_FILE_SETS]
            self._changed.add(UNIT_FILES_FILE)
            report["outcome"] = "read, now in the cache"
            return digest

    def stored_replays(
        self, directory: Path, day: str, *, allow_corrupt: bool = False
    ) -> dict[str, int | None] | None:
        """`replays.tables.stored_replays`, read again only for a day whose tables are new
        or have another key."""
        if allow_corrupt:
            return _ORIGINALS["stored_replays"](directory, day, allow_corrupt=True)
        key = [
            [table, *(_file_key(directory / replay_tables.table_name(day, table)) or ())]
            for table in replay_tables.TABLES
        ]
        entry = self._days.get(str(directory))
        if entry is not None and entry["key"] == key:
            self._day_counts["cached"] += 1
            return entry["stored"]
        stored = _ORIGINALS["stored_replays"](directory, day)
        self._days[str(directory)] = {"key": key, "stored": stored}
        self._changed.add(REPLAY_DAYS_FILE)
        self._day_counts["read"] += 1
        return stored

    @contextmanager
    def replay_days(self, tables: Path) -> Iterator[None]:
        """Reports how many days of the replay tables came from the cache."""
        self._day_counts = {"cached": 0, "read": 0}
        with self.progress.part(f"replay tables in {tables}") as report:
            yield
            counts = self._day_counts
            report["outcome"] = (
                f"{counts['cached'] + counts['read']:,} days, {counts['cached']:,} from the "
                f"cache, {counts['read']:,} read"
            )

    # --- saving

    def save(self) -> None:
        """Writes the files whose content changed; a cache that cannot be written is
        reported and left as it was."""
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            if GAME_STATES_FILE in self._changed:
                payload = io.BytesIO()
                self._states.write_ipc(payload)
                self._write(GAME_STATES_FILE, payload.getvalue())
            if UNIT_FILES_FILE in self._changed:
                self._write(UNIT_FILES_FILE, json.dumps(self._unit_sets).encode())
            if REPLAY_DAYS_FILE in self._changed:
                self._write(REPLAY_DAYS_FILE, json.dumps(self._days).encode())
        except OSError as error:
            self.progress.say(f"the plan's cache in {self.root} was not written: {error}")
            return
        self._changed.clear()

    # --- the game tables

    def _game_states(
        self, directory: Path, names: list[str], report: dict[str, str]
    ) -> pl.DataFrame:
        wanted = []
        for order, replay in enumerate(names):
            path = state_tables.table_path(decision_table.state_stem(directory, replay), "game")
            key = _file_key(path, regular=True)
            if key is not None:
                wanted.append((order, replay, str(path.absolute()), *key))
        frame = pl.DataFrame(
            wanted,
            schema={
                "order": pl.Int64,
                "replay_name": pl.String,
                "path": pl.String,
                "size": pl.Int64,
                "modified_ns": pl.Int64,
                "changed_ns": pl.Int64,
            },
            orient="row",
        )
        # a replay named twice is read once, and its rows come twice, as the rebuild's
        files = frame.unique("path", keep="first", maintain_order=True)
        known = self._states.select(_KEY_COLUMNS).unique()
        missing = files.join(known, on=list(_KEY_COLUMNS), how="anti", maintain_order="left")
        if not missing.is_empty():
            fresh = self._read_states(directory, missing)
            self._states = pl.concat(
                [self._states.filter(~pl.col("path").is_in(missing["path"].implode())), fresh],
                how="vertical",
            )
            self._changed.add(GAME_STATES_FILE)
        report["outcome"] = f"{len(files) - len(missing):,} from the cache, {len(missing):,} read"
        return (
            frame.join(self._states, on=list(_KEY_COLUMNS), how="inner")
            .filter(pl.col("row") != _NO_ROWS)
            .sort(["order", "row"])
            .select(list(_GAME_SCHEMA))
        )

    def _read_states(self, directory: Path, missing: pl.DataFrame) -> pl.DataFrame:
        """The ``game`` rows of each file of `missing`, each row with the key of its file.

        A group of files is read at once when it gives one row per file, in order, each
        naming its file's replay; otherwise one file at a time, so that a file of no row
        or of several cannot pass its rows to another.
        """
        parts = []
        said = time.monotonic()
        for done, group in enumerate(missing.iter_slices(READ_TOGETHER), start=1):
            names = group["replay_name"].to_list()
            rows = _ORIGINALS["game_states"](directory, names)
            if len(rows) == len(names) and rows["replay"].to_list() == names:
                keys = group.select(_KEY_COLUMNS)
                parts.append(rows.with_columns(row=pl.lit(0, pl.Int64)).hstack(keys))
            else:
                parts.extend(self._read_one_by_one(directory, group))
            if time.monotonic() - said > PROGRESS_EVERY_SECONDS:
                read = min(done * READ_TOGETHER, len(missing))
                self.progress.say(f"  {read:,} of {len(missing):,} read")
                said = time.monotonic()
        columns = self._empty_states().columns
        return pl.concat([part.select(columns) for part in parts], how="vertical")

    def _read_one_by_one(self, directory: Path, files: pl.DataFrame) -> list[pl.DataFrame]:
        parts = []
        for file in files.iter_rows(named=True):
            rows = _ORIGINALS["game_states"](directory, [file["replay_name"]])
            if rows.is_empty():
                rows = pl.DataFrame([{}], schema=_GAME_SCHEMA).with_columns(
                    row=pl.lit(_NO_ROWS, pl.Int64)
                )
            else:
                rows = rows.with_columns(row=pl.int_range(pl.len(), dtype=pl.Int64))
            key_types = self._empty_states().schema
            parts.append(
                rows.with_columns(
                    **{column: pl.lit(file[column], key_types[column]) for column in _KEY_COLUMNS}
                )
            )
        return parts

    def _empty_states(self) -> pl.DataFrame:
        return pl.DataFrame(
            schema={
                "path": pl.String,
                "size": pl.Int64,
                "modified_ns": pl.Int64,
                "changed_ns": pl.Int64,
                "row": pl.Int64,
                **_GAME_SCHEMA,
            }
        )

    # --- loading

    def _load_states(self) -> pl.DataFrame:
        empty = self._empty_states()
        payload = self._read(GAME_STATES_FILE)
        if payload is None:
            return empty
        try:
            found = pl.read_ipc(io.BytesIO(payload))
        except (OSError, pl.exceptions.PolarsError) as error:
            self._ignore(GAME_STATES_FILE, error)
            return empty
        if found.schema != empty.schema:
            self._ignore(GAME_STATES_FILE, "its columns are not the plan's")
            return empty
        return found

    def _load_unit_sets(self) -> list[dict[str, Any]]:
        found = self._read_json(UNIT_FILES_FILE)
        if not isinstance(found, list) or not all(map(_is_unit_set, found)):
            if found is not None:
                self._ignore(UNIT_FILES_FILE, "its entries are not the plan's")
            return []
        return found

    def _load_days(self) -> dict[str, Any]:
        found = self._read_json(REPLAY_DAYS_FILE)
        if not isinstance(found, dict) or not all(map(_is_day, found.values())):
            if found is not None:
                self._ignore(REPLAY_DAYS_FILE, "its entries are not the plan's")
            return {}
        return found

    def _read_json(self, name: str) -> Any:
        payload = self._read(name)
        if payload is None:
            return None
        try:
            return json.loads(payload)
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            self._ignore(name, error)
            return None

    def _read(self, name: str) -> bytes | None:
        """The payload of a cache file that this code wrote for this data directory and
        that is whole; None for any other."""
        try:
            content = (self.root / name).read_bytes()
        except FileNotFoundError:
            return None
        except OSError as error:
            self._ignore(name, error)
            return None
        first, _, payload = content.partition(b"\n")
        try:
            header = json.loads(first)
        except UnicodeDecodeError, json.JSONDecodeError:
            header = None
        if not isinstance(header, dict):
            self._ignore(name, "no header")
            return None
        if header.get("code") != self.version or header.get("data_dir") != self.data:
            return None
        if header.get("sha256") != hashlib.sha256(payload).hexdigest():
            self._ignore(name, "its checksum does not match")
            return None
        return payload

    def _write(self, name: str, payload: bytes) -> None:
        header = {
            "code": self.version,
            "data_dir": self.data,
            "sha256": hashlib.sha256(payload).hexdigest(),
        }
        target = self.root / name
        temporary = target.with_name(f".{name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
        try:
            temporary.write_bytes(json.dumps(header).encode() + b"\n" + payload)
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)

    def _ignore(self, name: str, reason: object) -> None:
        self.progress.say(
            f"the plan's cache {self.root / name} cannot be used ({reason}): it is rebuilt"
        )


def _is_unit_set(entry: object) -> bool:
    return (
        isinstance(entry, dict)
        and isinstance(entry.get("key"), list)
        and isinstance(entry.get("digest"), str)
        and len(entry["digest"]) == 64
        and isinstance(entry.get("pool"), list)
        and all(
            isinstance(item, list)
            and len(item) == 2
            and isinstance(item[0], str)
            and isinstance(item[1], int)
            for item in entry["pool"]
        )
    )


def _is_day(entry: object) -> bool:
    if not isinstance(entry, dict) or not isinstance(entry.get("key"), list):
        return False
    stored = entry.get("stored", False)
    return stored is None or (
        isinstance(stored, dict)
        and all(
            isinstance(replay, str) and (size is None or isinstance(size, int))
            for replay, size in stored.items()
        )
    )


def _pool_files(content: Path, packages: Iterable[Path]) -> list[list[str | int]]:
    """The pooled files of the unit files of `packages`, with their sizes, as
    `package.read_package` finds them; only to tell whether they are still there."""
    found: dict[str, int] = {}
    for package in packages:
        index = gzip.decompress(package.read_bytes())
        offset = 0
        while offset < len(index):
            name_length = index[offset]
            name = index[offset + 1 : offset + 1 + name_length].decode("utf-8")
            digest = index[offset + 1 + name_length : offset + 17 + name_length].hex()
            offset += 1 + name_length + 16 + 4 + 4
            if not name.lower().startswith(unitdefs.UNITS_PREFIX):
                continue
            pooled = content / "pool" / digest[:2] / f"{digest[2:]}.gz"
            found[str(pooled)] = pooled.stat().st_size
    return [[path, size] for path, size in sorted(found.items())]


def _pool_intact(pool: list[list[str | int]]) -> bool:
    for path, size in pool:
        key = _file_key(Path(path), regular=True)
        if key is None or key[0] != size:
            return False
    return True


@contextmanager
def lent(cache: PlanCache) -> Iterator[None]:
    """The cached calls in place of the rebuild's own while a plan runs, so that the
    fingerprints the rebuild's functions take come from the cache too. One cache at a
    time: the modules are shared by the whole process."""
    if _lent_to:
        raise RuntimeError("the rebuild's functions are already lent to a plan's cache")
    replaced = [
        (decision_table, "game_states", cache.game_states),
        (rebuild, "_unit_files", cache.unit_files),
        (replay_tables, "stored_replays", cache.stored_replays),
    ]
    for module, name, _ in replaced:
        # a renamed function would leave the plan reading without its cache, silently
        if not hasattr(module, name):
            raise AttributeError(f"{module.__name__} has no {name} for the plan's cache")
    _lent_to.append(cache)
    originals = [(module, name, getattr(module, name)) for module, name, _ in replaced]
    try:
        for module, name, cached in replaced:
            setattr(module, name, cached)
        yield
    finally:
        for module, name, original in originals:
            setattr(module, name, original)
        _lent_to.clear()


def _file_key(path: Path, *, regular: bool = False) -> FileKey:
    """What identifies a file without opening it, as the rebuild's fingerprints take it;
    None when there is none, or with `regular` when it is no regular file."""
    try:
        found = path.stat()
    except FileNotFoundError:
        return None
    if regular and not stat.S_ISREG(found.st_mode):
        return None
    return (found.st_size, found.st_mtime_ns, found.st_ctime_ns)
