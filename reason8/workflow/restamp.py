"""Renew the records of the rebuild's steps after a change that changes no output.

Usage::

    uv run reason8 workflow restamp --suffix=-v6 --base <commit>
    uv run reason8 workflow restamp --suffix=-v6 --base <commit> --games 40

A step's record (`reason8.context.rebuild_cache`) holds the fingerprints of its inputs, so
an edit of its code, or of ``uv.lock``, makes the rebuild refuse hours of tables even when
the edit changes no output, as a speed-up or a new dependency does. Restamp takes the
options of ``context rebuild`` and ``--base``, the commit whose code built the stored
tables, and goes through the steps in order:

- a step whose record matches is left as it is;
- a step whose code changed is refused when the edit is of the rebuild itself or of a
  definition a later step's builder reaches (`reason8.workflow.used_code`), since the
  compared builds cannot show it; otherwise it is built on a few of its games twice, with
  the base's code and with this code, into ``<data>/scratch/workflow-restamp``, and the two
  builds are compared file by file. Equal builds renew the record with the new fingerprints
  and the same files; the first difference refuses it and every step after it. A build on a
  few games cannot be compared with the stored table itself: its columns and numberings
  come from the games it is given;
- a change of ``uv.lock`` is renewed when it only adds packages: every package of the
  base's lock file is locked with the same entries, and the project's own entry declares
  every dependency it declared, which leaves every calculation as it was;
- a step whose only changed input is the record of the step before it, which restamp
  renewed, has its record renewed without a build: its inputs' files are the same;
  but after a change of the decision table's code the policy table is built and compared
  too, since its builder calls some of that code;
- any other change, of the games, the state or the settings, is refused: that is a
  rebuild.

The base must be the code that built the tables: its fingerprints of each step's code and
of ``uv.lock`` must be the ones the records hold. Only the decision table and the policy
table can be built on a few games yet. A renewed record keeps, under ``previous``, the
fingerprints of the records it replaced, which is how the step after it knows its changed
input was renewed.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tomllib
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from reason8.context import rebuild
from reason8.context.rebuild_cache import MARKER, fingerprint, read_record, write_record
from reason8.context.rebuild_cache import _files as recorded_files
from reason8.context.sample import description_path
from reason8.paths import REPO_ROOT, data_dir
from reason8.workflow import plan, used_code
from reason8.workflow import run as building
from reason8.workflow.chain import POLICY_STEPS, REBUILD_STEPS

#: The games each compared step is built on, by default.
GAMES = 20
#: The steps that can be built on a few games and compared.
COMPARED = ("decisions", "policy")
#: For each step after the first, the input that holds the record of the step before it.
UPSTREAM = {
    "policy": ("decisions", "decisions"),
    "policy samples": ("table", "policy"),
    "army": ("policy", "policy"),
    "army samples": ("table", "army"),
}
#: This code's package folder, which the steps' code fingerprints cover.
CODE_ROOT = Path(rebuild.__file__).parents[1]
#: The rebuild's own code: restamp calls the builders as the base's rebuild does (`BUILD`),
#: so an edit of it would not show in the compared builds.
REBUILD_ITSELF = ("context/rebuild.py", "context/rebuild_cache.py")
#: What the rebuild calls to build each step that cannot be compared on a few games yet.
LATER_BUILDERS = {
    "policy samples": (
        ("policy/samples.py", "prepare"),
        ("policy/samples.py", "check_player_selection"),
    ),
    "army": (("analysis/army.py", "prepare_classes"), ("context/army.py", "build")),
    "army samples": (("army/samples.py", "prepare"),),
}
#: The column that names the game of a row.
GAME = "match_id"
#: The keys of a manifest that say how and when it was built, not what it holds: when, from
#: which commit, how long it took and how large its files came out. They are left out when
#: two builds are compared.
HOW_BUILT = ("built_at", "code", "build_seconds", "bytes")
#: The file that says how a step was built and what of.
MANIFEST = "manifest.json"
#: Files that repeat the manifest in words, with the same build details, and are not
#: compared.
DESCRIPTIONS = ("README.md",)
#: What a suffix may hold: it names folders.
SUFFIX = re.compile(r"[A-Za-z0-9_.-]*")
TITLES = {
    "decisions": "decision table",
    "policy": "policy table",
    "policy samples": "policy samples",
    "army": "army table",
    "army samples": "army samples",
}


class Refused(Exception):
    """A step whose record restamp does not renew, with the reason."""


@dataclass(frozen=True)
class Compared:
    """One file of the two builds of a step: what was compared and how many rows."""

    path: str
    rows: int
    how: str


def add_arguments(parser: argparse.ArgumentParser) -> None:
    rebuild.add_arguments(parser)
    parser.add_argument(
        "--base",
        help="the commit whose code built the stored tables (default: the one the decision "
        "table's manifest names, when it had no uncommitted changes)",
    )
    parser.add_argument(
        "--games",
        type=_positive,
        default=GAMES,
        help=f"games each compared step is built on (default {GAMES})",
    )


def _positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"{value}: at least one game")
    return value


def run(args: argparse.Namespace) -> int:
    if not SUFFIX.fullmatch(args.suffix) or args.suffix in (".", ".."):
        print(f"refused: --suffix {args.suffix!r} may hold letters, digits, '_', '.' and '-'")
        return 1
    area = data_dir() / building.DOIT_AREA
    area.mkdir(parents=True, exist_ok=True)
    with building.only_run(area / "lock") as held:
        if not held:
            print(f"refused: a workflow run, or a step one started, still runs on {data_dir()}")
            return 1
        try:
            restamp(args)
        except Refused as refusal:
            print(f"refused: {refusal}", flush=True)
            return 1
    return 0


def restamp(args: argparse.Namespace) -> None:
    """Renews the records of the steps in order, and raises `Refused` at the first step
    whose record it cannot renew; the steps before it stay renewed."""
    outputs = rebuild.names(args.suffix)
    sample = _read(args.sample, "the sample of games")
    inputs = plan.step_inputs(args, outputs, sample)
    steps = [step for step in REBUILD_STEPS if args.only != "policy" or step in POLICY_STEPS]
    scratch = data_dir().absolute() / "scratch" / "workflow-restamp" / f"rebuild{args.suffix}"
    _clear(scratch)
    ref = args.base or _built_from(outputs["decisions"])
    base = Base(ref, scratch / "base-code") if ref else None
    # the records as the base's code wrote them, before restamp renews any of them
    recorded = {step: _completed_record(outputs[step]) for step in steps}
    builds = Builds(args, outputs, sample, scratch, base, recorded)
    for step in steps:
        title, output = TITLES[step], outputs[step]
        record = recorded[step]
        try:
            if problem := plan.reuse_problem(step, outputs):
                raise Refused(f"{title}: {problem}")
            fresh = inputs[step]()
        except (OSError, pl.exceptions.PolarsError) as error:
            raise Refused(f"{title}: an input cannot be read: {error}") from error
        changed = sorted(
            name
            for name in fresh.keys() | record["inputs"].keys()
            if fresh.get(name) != record["inputs"].get(name)
        )
        if not changed:
            print(f"{title}: its record matches, nothing to renew", flush=True)
            continue
        print(f"{title}: changed inputs ({', '.join(changed)})", flush=True)
        for name in changed:
            match name:
                case "code":
                    _check_code(step, title, builds)
                case "dependencies":
                    _check_dependencies(recorded["decisions"], base)
                case _ if _renewed_upstream(step, name, record, outputs):
                    print(
                        f"  {name}: the {TITLES[UPSTREAM[step][1]]}'s renewed record, of the "
                        "same files",
                        flush=True,
                    )
                case _:
                    raise Refused(
                        f"{title}: changed inputs ({name}); only a change of code or uv.lock "
                        "is renewed, and this one is a rebuild"
                    )
        renew(output, fresh, record)
        print(f"  renewed {output / MARKER}", flush=True)
    shutil.rmtree(scratch, ignore_errors=True)


def _read(path: Path, what: str) -> pl.DataFrame:
    try:
        return pl.read_parquet(path)
    except (OSError, pl.exceptions.PolarsError) as error:
        raise Refused(f"{what} cannot be read: {error}") from error


def _clear(scratch: Path) -> None:
    """Removes what an earlier restamp left in scratch, so that no earlier games or base
    code are built on."""
    try:
        shutil.rmtree(scratch)
    except FileNotFoundError:
        pass
    except OSError as error:
        raise Refused(
            f"{scratch}: what an earlier restamp left cannot be removed: {error}"
        ) from error


def _built_from(decisions: Path) -> str | None:
    """The commit the decision table's manifest says built it, when it had no uncommitted
    changes; the base's fingerprints are still checked against the records."""
    try:
        code = json.loads((decisions / MANIFEST).read_text()).get("code", {})
    except OSError, json.JSONDecodeError, AttributeError:
        return None
    if not isinstance(code, dict) or code.get("dirty") is not False:
        return None
    commit = code.get("commit")
    return commit if isinstance(commit, str) and commit else None


def renew(output: Path, inputs: dict[str, str], record: dict) -> None:
    """Writes the record with the new fingerprints and the same files, keeping what the
    record it replaces was, as the next step's record fingerprints it."""
    replaced = fingerprint([output / MARKER], contents=True)
    write_record(
        output / MARKER,
        {
            "inputs": inputs,
            "files": record["files"],
            "previous": [*record.get("previous", []), replaced],
        },
    )


def choose_games(games: pl.DataFrame, count: int) -> pl.DataFrame:
    """`count` games spread over the maps, as evenly as their number allows (the first maps
    by name take the remainder, and a map with too few games leaves its share to the
    others), and within a map over its game versions and the months they cover: its games
    ordered by game version, then by a hash of the match, are taken at evenly spaced places,
    so a version with more games gives more of them."""
    maps = {
        name: games.filter(pl.col("map") == name)
        .with_columns(order=pl.col(GAME).map_elements(_match_hash, return_dtype=pl.String))
        .sort("game", "order")
        for name in sorted(games["map"].unique())
    }
    shares = dict.fromkeys(maps, 0)
    left = min(count, games.height)
    while left:
        open_maps = [name for name in maps if shares[name] < maps[name].height]
        for name in open_maps[:left]:
            shares[name] += 1
        left -= min(left, len(open_maps))
    chosen = [
        of_map[_evenly_spaced(of_map.height, shares[name])]
        for name, of_map in maps.items()
        if shares[name]
    ]
    return pl.concat(chosen).drop("order").sort(GAME)


def _evenly_spaced(length: int, count: int) -> list[int]:
    return [math.floor((place + 0.5) * length / count) for place in range(count)]


def compare_builds(base: Path, new: Path) -> Iterator[Compared]:
    """Compares two builds of a step on the same games, every file, giving each file as it
    is found equal and raising `Refused` at the first difference: Parquet files by their
    columns, types and rows in order, manifests but for how they were built (`HOW_BUILT`),
    others byte for byte, but for the descriptions in words (`DESCRIPTIONS`)."""
    held_by_base, held_by_new = _relative(base), _relative(new)
    if held_by_base != held_by_new:
        only = sorted(held_by_base ^ held_by_new)[0]
        side = "base" if only in held_by_base else "new"
        raise Refused(f"{only}: only the {side} build has it")
    for name in sorted(held_by_base):
        yield _compare_file(base / name, new / name, name)


def _relative(directory: Path) -> frozenset[str]:
    return frozenset(
        str(path.relative_to(directory))
        for path in directory.rglob("*")
        if path.is_file() and path.name != MARKER
    )


def _compare_file(base: Path, new: Path, name: str) -> Compared:
    if base.name in DESCRIPTIONS:
        return Compared(name, 0, "not compared: it repeats the manifest in words")
    match base.suffix:
        case ".parquet":
            return _compare_rows(base, new, name)
        case ".json" if base.name == MANIFEST:
            earlier, later = json.loads(base.read_text()), json.loads(new.read_text())
            if _what_it_holds(earlier) != _what_it_holds(later):
                raise Refused(f"{name}: differs, apart from {', '.join(HOW_BUILT)}")
            return Compared(name, 0, f"equal but for {', '.join(HOW_BUILT)}")
        case _:
            if base.read_bytes() != new.read_bytes():
                raise Refused(f"{name}: differs")
            return Compared(name, 0, "equal, byte for byte")


def _compare_rows(base: Path, new: Path, name: str) -> Compared:
    """Compares two Parquet files a column at a time, so that two columns at most are held
    in memory."""
    schema, other = pl.read_parquet_schema(base), pl.read_parquet_schema(new)
    if schema != other:
        raise Refused(f"{name}: other columns or types: base {dict(schema)}, new {dict(other)}")
    rows = pl.scan_parquet(base).select(pl.len()).collect().item()
    other_rows = pl.scan_parquet(new).select(pl.len()).collect().item()
    if rows != other_rows:
        raise Refused(f"{name}: {rows:,} rows in the base build, {other_rows:,} in the new")
    for column in schema:
        earlier = pl.read_parquet(base, columns=[column]).to_series()
        later = pl.read_parquet(new, columns=[column]).to_series()
        differs = earlier.ne_missing(later)
        if not differs.any():
            continue
        at = differs.arg_true()[0]
        game = ""
        if GAME in schema:
            game = f"match {pl.read_parquet(base, columns=[GAME]).to_series()[at]}, "
        raise Refused(
            f"{name}: {game}row {at}, column {column}: base {earlier[at]!r}, new {later[at]!r}"
        )
    return Compared(name, rows, "equal, row by row")


def _what_it_holds(value):
    match value:
        case dict():
            return {
                key: _what_it_holds(item) for key, item in value.items() if key not in HOW_BUILT
            }
        case list():
            return [_what_it_holds(item) for item in value]
        case _:
            return value


def _check_code(step: str, title: str, builds: Builds) -> None:
    """Compares the builds of `step` and of the compared steps after it with the base's code
    and with this code, after refusing an edit the builds cannot show: of the rebuild itself,
    or of a definition that a later step's builder reaches too."""
    if step not in COMPARED:
        raise Refused(
            f"{title}: its code changed, and it cannot be built on a few games yet: rebuild it"
        )
    if step in builds.compared:
        if builds.compared[step] != code_files(step):
            raise Refused(f"{title}: its code changed while restamp compared it: run it again")
        print("  code: compared with the step before it, whose builds hold it", flush=True)
        return
    base = builds.base
    if base is None:
        raise Refused(f"{title}: its code changed: give --base, the commit whose code built it")
    # the policy table's builder calls code of the decision table's fingerprint and keeps
    # what it gives that the decision table leaves out, so it is compared too, before the
    # decision table's record is renewed; every step built is checked before any build
    built = COMPARED[COMPARED.index(step) :]
    # the code as it is checked, which the builds below run
    compared_code = {checked: code_files(checked) for checked in built}
    for checked in built:
        builds.check_base(checked)
        edited = _edited_files(checked, base, compared_code[checked])
        print(
            f"  {TITLES[checked]}'s code: files that differ from {base.ref}: "
            f"{', '.join(edited) or 'none'}",
            flush=True,
        )
        _check_edits(TITLES[checked], edited, base)
    games = builds.games()
    for compared_step in built:
        print(
            f"  {TITLES[compared_step]}: built on {games.height} games with the code of "
            f"{base.ref} and with this code: {_described(games)}",
            flush=True,
        )
        for compared in compare_builds(
            builds.at("base", compared_step), builds.at("new", compared_step)
        ):
            print(f"    {compared.path:<44} {compared.rows:>10,} rows {compared.how}", flush=True)
        builds.compared[compared_step] = compared_code[compared_step]


def _edited_files(step: str, base: Base, now: dict[str, str]) -> list[str]:
    """The files of `step`'s code fingerprint that differ between the base and this code
    (`now`, as `code_files` gives it), below the package folder."""
    earlier = base.fingerprints()["files"][step]
    return sorted(
        name for name in earlier.keys() | now.keys() if earlier.get(name) != now.get(name)
    )


def _check_edits(title: str, edited: list[str], base: Base) -> None:
    if itself := [name for name in edited if name in REBUILD_ITSELF]:
        raise Refused(
            f"{title}: {itself[0]} changed: restamp builds the steps as the rebuild of "
            f"{base.ref} does, so it cannot show what the rebuild's own edit does: rebuild it"
        )
    changed = used_code.changed_definitions(base.tree / CODE_ROOT.name, CODE_ROOT, edited)
    for later, roots in LATER_BUILDERS.items():
        # what the builders reach with either code: a call the edit takes away from one
        # of them still makes its stored output, which a later restamp would renew
        reached = sorted(
            changed
            & (
                used_code.reached(CODE_ROOT, roots)
                | used_code.reached(base.tree / CODE_ROOT.name, roots)
            )
        )
        if reached:
            name, definition = reached[0]
            raise Refused(
                f"{title}: {definition} of {name} changed, and the {TITLES[later]}' builder "
                "calls it too, which cannot be built on a few games yet: rebuild from there"
            )
    print(
        "  code: changed definitions, none of them called by a later step's builder: "
        + (", ".join(f"{definition} ({name})" for name, definition in sorted(changed)) or "none"),
        flush=True,
    )


def code_files(step: str, root: Path | None = None) -> dict[str, str]:
    """A hash of each file of `step`'s code fingerprint, by its path below the package
    folder `root` (this code's by default)."""
    root = CODE_ROOT if root is None else root
    return {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for pattern in rebuild._CODE[step]
        for path in sorted(root.glob(pattern))
    }


def _check_dependencies(record: dict, base: Base | None) -> None:
    """A change of uv.lock that only adds packages, every package of the base locked with the
    same entries, leaves what every step imports as it was."""
    if base is None:
        raise Refused("uv.lock changed: give --base, the commit whose code built the tables")
    if base.fingerprints()["dependencies"] != record["inputs"].get("dependencies"):
        raise Refused(f"uv.lock of {base.ref} is not the one the tables were built with")
    before = tomllib.loads((base.tree / "uv.lock").read_text())
    now = tomllib.loads((REPO_ROOT / "uv.lock").read_text())
    for key in sorted(before.keys() - {"package"} | now.keys() - {"package"}):
        if before.get(key) != now.get(key):
            raise Refused(
                f"uv.lock: its {key} changed from {before.get(key)!r} to {now.get(key)!r}"
            )
    project = _project(before)
    if project and not _project(now):
        raise Refused("uv.lock: the project's own entry was removed")
    _check_project(project, _project(now))
    earlier, later = _by_name(before), _by_name(now)
    for name in sorted(earlier):
        if name not in later:
            raise Refused(f"uv.lock: {name} was removed")
        if earlier[name] != later[name]:
            versions = sorted(json.loads(entry).get("version", "") for entry in later[name])
            raise Refused(f"uv.lock: {name} is locked otherwise, now as {', '.join(versions)}")
    added = sorted(later.keys() - earlier.keys())
    print(
        f"  dependencies: uv.lock adds {', '.join(added) or 'no package'}; every package of "
        f"{base.ref} is locked as it was",
        flush=True,
    )


def _check_project(before: dict, now: dict, at: str = "the project") -> None:
    """Refuses a change of the project's own entry other than an added dependency: every
    dependency it declared is declared as it was, with its extras and markers."""
    for key, value in before.items():
        if key not in now:
            raise Refused(f"uv.lock: {at} no longer has {key}")
        match value:
            case dict():
                _check_project(value, now[key], f"{at}, {key}")
            case list():
                declared = {json.dumps(item, sort_keys=True) for item in now[key]}
                for item in value:
                    if json.dumps(item, sort_keys=True) not in declared:
                        raise Refused(f"uv.lock: {at}, {key}: {item!r} was removed or changed")
            case _ if value != now[key]:
                raise Refused(f"uv.lock: {at}, {key}: {value!r} is now {now[key]!r}")


def _project(lock: dict) -> dict:
    """The project's own entry, the package uv locks from the folder of the lock file."""
    for package in lock.get("package", []):
        if _is_project(package):
            return package
    return {}


def _is_project(package: dict) -> bool:
    source = package.get("source", {})
    return source.get("editable") == "." or source.get("virtual") == "."


def _by_name(lock: dict) -> dict[str, frozenset[str]]:
    """Each package's whole entries, but the project's own (`_check_project`). A package
    can be locked several times, for different platforms; its markers, files and hashes
    count too."""
    entries: dict[str, set[str]] = {}
    for package in lock.get("package", []):
        if _is_project(package):
            continue
        entries.setdefault(package["name"], set()).add(json.dumps(package, sort_keys=True))
    return {name: frozenset(found) for name, found in entries.items()}


class Base:
    """The tree of the commit whose code built the stored tables, unpacked into scratch."""

    def __init__(self, ref: str, tree: Path) -> None:
        self.ref, self._tree = ref, tree
        self._fingerprints: dict | None = None

    @property
    def tree(self) -> Path:
        """The commit's files, unpacked the first time they are needed."""
        if not self._tree.is_dir():
            self._unpack()
        return self._tree

    def _unpack(self) -> None:
        ref, tree = self.ref, self._tree
        archive = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "archive", "--format=tar", ref],
            capture_output=True,
            check=False,
        )
        if archive.returncode:
            raise Refused(f"--base {ref}: {archive.stderr.decode().strip()}")
        tree.mkdir(parents=True)
        with tarfile.open(fileobj=io.BytesIO(archive.stdout)) as unpacked:
            unpacked.extractall(tree, filter="data")

    def fingerprints(self) -> dict:
        """The base's fingerprints of each compared step's code and of uv.lock, as its own
        rebuild takes them."""
        if self._fingerprints is None:
            self._fingerprints = json.loads(run_in(self.tree, {"fingerprints": list(COMPARED)}))
        return self._fingerprints


class Builds:
    """The compared steps built on the chosen games, with the base's code and with this
    code, each into its own folder in scratch."""

    def __init__(
        self,
        args: argparse.Namespace,
        outputs: dict[str, Path],
        sample: pl.DataFrame,
        scratch: Path,
        base: Base | None,
        recorded: dict[str, dict],
    ) -> None:
        self.args, self.outputs, self.sample = args, outputs, sample
        self.scratch, self.base, self.recorded = scratch, base, recorded
        #: The steps built and compared so far, with the hashes of the code compared.
        self.compared: dict[str, dict[str, str]] = {}
        self._games: pl.DataFrame | None = None
        self._built: dict[tuple[str, str], Path] = {}

    def check_base(self, step: str) -> None:
        """Refuses a base whose code of `step` and of the steps built before it, or whose
        uv.lock, is not what the stored tables' records hold: its builds would not be the
        ones that made them."""
        built = COMPARED[: COMPARED.index(step) + 1]
        fingerprints = self.base.fingerprints()
        for earlier in built:
            if fingerprints["code"][earlier] != self.recorded[earlier]["inputs"].get("code"):
                raise Refused(
                    f"{TITLES[earlier]}: the code of {self.base.ref} is not the code that built it"
                )
        if fingerprints["dependencies"] != self.recorded["decisions"]["inputs"].get("dependencies"):
            raise Refused(f"uv.lock of {self.base.ref} is not the one the tables were built with")

    def games(self) -> pl.DataFrame:
        """The games built: `--games` of those the decision table holds rows of, and of
        those it left out, a tenth as many of each reason given, at least one, so that an
        edit that lets one in shows in the rows."""
        if self._games is None:
            path = self.outputs["decisions"] / "games.parquet"
            games = _read(path, "the decision table's games")
            if missing := sorted({GAME, "map", "game"} - set(games.columns)):
                raise Refused(f"{path}: it has no column {', '.join(missing)}")
            if unnamed := [name for name in (GAME, "map") if games[name].null_count()]:
                raise Refused(f"{path}: a game has no {unnamed[0]}")
            if "status" not in games.columns:
                games = games.with_columns(status=pl.lit("ok"))
            held = games.filter(pl.col("status") == "ok")
            if held.is_empty():
                raise Refused(f"{self.outputs['decisions']}: no game of it can be built")
            chosen = [
                choose_games(held.select(GAME, "map", "game"), self.args.games).with_columns(
                    left_out=pl.lit(False)
                )
            ]
            left_out = games.filter(pl.col("status") != "ok")
            for status in sorted(left_out["status"].unique().drop_nulls()):
                chosen.append(
                    choose_games(
                        left_out.filter(pl.col("status") == status).select(GAME, "map", "game"),
                        max(1, self.args.games // 10),
                    ).with_columns(left_out=pl.lit(True))
                )
            self._games = pl.concat(chosen).sort(GAME)
        return self._games

    def at(self, side: str, step: str) -> Path:
        """The step built with the code of `side` (``base`` or ``new``), after the steps
        before it were built the same way."""
        if (side, step) in self._built:
            return self._built[side, step]
        out = self.scratch / side / TITLES[step].replace(" ", "-")
        request = {"step": step, "out": str(out), **self._settings()}
        match step:
            case "decisions":
                request["sample"] = str(self._sample())
            case "policy":
                request["decisions"] = str(self.at(side, "decisions"))
            case _:
                raise Refused(f"the {TITLES[step]} cannot be built on a few games yet")
        out.parent.mkdir(parents=True, exist_ok=True)
        build_in(self.base.tree if side == "base" else REPO_ROOT, request)
        self._built[side, step] = out
        return out

    def _sample(self) -> Path:
        path = self.scratch / "sample.parquet"
        if not path.is_file():
            self.scratch.mkdir(parents=True, exist_ok=True)
            chosen = self.games()[GAME].implode()
            self.sample.filter(pl.col(GAME).is_in(chosen)).write_parquet(path)
            # the decision table's manifest says how its sample was drawn
            if (described := description_path(self.args.sample)).is_file():
                shutil.copyfile(described, description_path(path))
        return path

    def _settings(self) -> dict:
        args = self.args
        return {
            "state_dir": str(args.state_dir.absolute()),
            "inputs": str(args.inputs.absolute()) if args.inputs else None,
            "memory": args.memory,
            "workers": args.workers,
        }


def build_in(tree: Path, request: dict) -> None:
    """Builds a step as `request` says with the code of `tree`, in a process of its own so
    that the base's code and this code each run alone."""
    run_in(tree, request)


def run_in(tree: Path, request: dict) -> str:
    """Runs `BUILD` with the code of `tree` and returns what it printed."""
    environment = {
        **os.environ,
        "PYTHONPATH": str(tree),
        "REASON8_DATA_DIR": str(data_dir().absolute()),
    }
    done = subprocess.run(
        [sys.executable, "-c", BUILD, json.dumps(request)],
        cwd=tree,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
        # the run's lock, inherited, holds while a build outlives restamp
        close_fds=False,
    )
    if done.returncode:
        raise Refused(f"building with the code of {tree} failed: {done.stderr.strip()[-2000:]}")
    return done.stdout


#: The program a build runs in its process: it calls the builders as `context rebuild`
#: calls them, with the code it finds on its path, or prints that code's fingerprints.
BUILD = """
import json, sys
from pathlib import Path
import polars as pl
from reason8.context import inputs_and_answers, policy, rebuild
from reason8.context import table as decision_table
from reason8.context.rebuild_cache import fingerprint
from reason8.openings import dataset as openings
from reason8.paths import data_dir
from reason8.replays import tables as replay_tables

request = json.loads(sys.argv[1])
if "fingerprints" in request:
    import hashlib
    root, package = Path(rebuild.__file__).parents[2], Path(rebuild.__file__).parents[1]
    print(json.dumps({
        "code": {step: rebuild._code(step) for step in request["fingerprints"]},
        "files": {
            step: {
                str(path.relative_to(package)): hashlib.sha256(path.read_bytes()).hexdigest()
                for pattern in rebuild._CODE[step]
                for path in sorted(package.glob(pattern))
            }
            for step in request["fingerprints"]
        },
        "dependencies": fingerprint([root / "uv.lock"], contents=True, base=root),
    }))
    sys.exit(0)
step, out = request["step"], Path(request["out"])
workers = rebuild.workers_for(step, request["memory"], request["workers"])
log = lambda message: print(message, file=sys.stderr, flush=True)
inputs = Path(request["inputs"]) if request["inputs"] else None
if step == "decisions":
    sample = pl.read_parquet(request["sample"])
    decision_table.build_table(
        out, sample, source=openings.dataset_dir(), states=Path(request["state_dir"]),
        sample_path=Path(request["sample"]), keep_roles=inputs_and_answers.load(inputs).roles,
        games_per_chunk=decision_table.GAMES_PER_CHUNK, workers=workers, log=log,
    )
elif step == "policy":
    policy.build_policy_table(
        out, decisions=Path(request["decisions"]), source=openings.dataset_dir(),
        states=Path(request["state_dir"]), tables=replay_tables.tables_dir(),
        content=data_dir() / "bar", workers=workers, log=log,
    )
"""


def _match_hash(match_id: int) -> str:
    return hashlib.sha256(str(match_id).encode()).hexdigest()


def _described(games: pl.DataFrame) -> str:
    maps = games.group_by("map").len().sort("map")
    spread = ", ".join(f"{count} on {name}" for name, count in maps.iter_rows())
    left_out = games["left_out"].sum() if "left_out" in games.columns else 0
    return (
        f"{spread}; {games['game'].n_unique()} game versions; {left_out} of them left out of "
        "the stored decision table"
    )


def _completed_record(output: Path) -> dict:
    if output.with_name(output.name + ".building").exists():
        raise Refused(f"{output}: a build of it is unfinished")
    try:
        record = read_record(output / MARKER)
    except ValueError as error:
        raise Refused(str(error)) from error
    if "files" not in record or not isinstance(record.get("inputs"), dict):
        raise Refused(f"{output}: its record says it is not complete")
    # the same fingerprint of the files as the rebuild's, so that it matches exactly
    if record["files"] != recorded_files(output):
        raise Refused(f"{output}: its files changed since its record was written")
    return record


def _renewed_upstream(step: str, name: str, record: dict, outputs: dict[str, Path]) -> bool:
    """Whether the changed input `name` is the record of the step before, renewed since
    this step's record was written."""
    if step not in UPSTREAM or UPSTREAM[step][0] != name:
        return False
    upstream = read_record(outputs[UPSTREAM[step][1]] / MARKER)
    return record["inputs"].get(name) in upstream.get("previous", [])
